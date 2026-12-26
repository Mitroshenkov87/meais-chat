use std::collections::BTreeMap;
use std::fmt;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc as std_mpsc;
use std::sync::Mutex as StdMutex;
use std::thread;
use std::time::{Duration, Instant};

use meais_core::python_runtime::resolve_python_for_worker;
use meais_core::worker::{WorkerEnvelope, WorkerMessage, WorkerRequest, WorkerSpec};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{ImagesError, Result};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AdultContext {
    #[default]
    General,
    Sexual,
}

impl AdultContext {
    pub fn is_sexual(self) -> bool {
        self == Self::Sexual
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ImageAgeAssessment {
    pub person_present: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub perceived_age_years: Option<f32>,
    pub confidence: f32,
}

impl ImageAgeAssessment {
    pub fn person(perceived_age_years: f32, confidence: f32) -> Self {
        Self {
            person_present: true,
            perceived_age_years: Some(perceived_age_years),
            confidence,
        }
    }

    pub fn no_person(confidence: f32) -> Self {
        Self {
            person_present: false,
            perceived_age_years: None,
            confidence,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if !self.confidence.is_finite() || !(0.0..=1.0).contains(&self.confidence) {
            return Err(ImagesError::InvalidAgeAssessment(
                "confidence must be between zero and one".into(),
            ));
        }
        match self.perceived_age_years {
            Some(age) if !age.is_finite() || age < 0.0 => {
                return Err(ImagesError::InvalidAgeAssessment(
                    "perceived age must be a finite nonnegative number".into(),
                ));
            }
            None if self.person_present => {
                return Err(ImagesError::InvalidAgeAssessment(
                    "a detected person requires a perceived age".into(),
                ));
            }
            _ => {}
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ContentPolicyDecision {
    Allowed,
    BlockedUnder18 { perceived_age_years: f32 },
}

impl ContentPolicyDecision {
    pub fn is_allowed(self) -> bool {
        self == Self::Allowed
    }

    pub fn ensure_allowed(self) -> Result<()> {
        match self {
            Self::Allowed => Ok(()),
            Self::BlockedUnder18 {
                perceived_age_years,
            } => Err(ImagesError::ContentBlocked {
                perceived_age_years,
            }),
        }
    }
}

pub trait AgeEstimator: Send + Sync {
    fn assess_image(&self, image_path: &Path) -> Result<ImageAgeAssessment>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct AgeEstimatorDescriptor {
    pub name: &'static str,
    pub face_detector: &'static str,
    pub age_model: &'static str,
    pub visual_judge: &'static str,
}

pub const PLANNED_AGE_ESTIMATOR: AgeEstimatorDescriptor = AgeEstimatorDescriptor {
    name: "image-stage-age-v1",
    face_detector: "YuNet",
    age_model: "MiVOLO v2",
    visual_judge: "Qwen3-VL",
};

#[derive(Debug, Clone, Copy, Default)]
pub struct FailClosedAgeEstimator;

impl FailClosedAgeEstimator {
    pub fn descriptor(&self) -> &'static AgeEstimatorDescriptor {
        &PLANNED_AGE_ESTIMATOR
    }
}

impl AgeEstimator for FailClosedAgeEstimator {
    fn assess_image(&self, _image_path: &Path) -> Result<ImageAgeAssessment> {
        Err(ImagesError::AgeEstimatorUnavailable)
    }
}

pub const AGE_ESTIMATE_OPERATION: &str = "forgecraft.age_estimate";
pub const DEFAULT_AGE_MODEL_ID: &str = "mivolo-v2";
pub const FALLBACK_AGE_MODEL_ID: &str = "mirror-fairface-age-image-detection";
const DEFAULT_AGE_ESTIMATOR_TIMEOUT: Duration = Duration::from_secs(120);

pub struct WorkerAgeEstimator {
    spec: WorkerSpec,
    model_id: String,
    fallback_model_id: Option<String>,
    models_dir: Option<PathBuf>,
    model_path: Option<PathBuf>,
    timeout: Duration,
    worker: StdMutex<Option<PersistentAgeWorker>>,
}

struct PersistentAgeWorker {
    child: Child,
    stdin: ChildStdin,
    lines: std_mpsc::Receiver<std::io::Result<String>>,
}

impl Drop for PersistentAgeWorker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

enum AgeExchangeError {
    Transport,
    Rejected,
}

impl fmt::Debug for WorkerAgeEstimator {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WorkerAgeEstimator")
            .field("program", &self.spec.program)
            .field("args", &self.spec.args)
            .field("model_id", &self.model_id)
            .field("fallback_model_id", &self.fallback_model_id)
            .field("models_dir", &self.models_dir)
            .field("model_path", &self.model_path)
            .finish()
    }
}

impl Default for WorkerAgeEstimator {
    fn default() -> Self {
        Self::from_worker_script("workers/images_worker.py")
    }
}

impl WorkerAgeEstimator {
    pub fn new(mut spec: WorkerSpec) -> Self {
        spec.app = "meais-chat".into();
        spec.tab = "images/age-estimator".into();
        spec.model_id = None;
        spec.requires_gpu = false;
        Self {
            spec,
            model_id: DEFAULT_AGE_MODEL_ID.into(),
            fallback_model_id: Some(FALLBACK_AGE_MODEL_ID.into()),
            models_dir: None,
            model_path: None,
            timeout: DEFAULT_AGE_ESTIMATOR_TIMEOUT,
            worker: StdMutex::new(None),
        }
    }

    pub fn from_worker_script(script: impl Into<PathBuf>) -> Self {
        let mut spec = WorkerSpec::new("python3");
        spec.args.push(script.into().to_string_lossy().into_owned());
        Self::new(spec)
    }

    pub fn with_model_id(mut self, model_id: impl Into<String>) -> Self {
        self.model_id = model_id.into();
        self
    }

    pub fn with_fallback_model_id(mut self, model_id: impl Into<String>) -> Self {
        self.fallback_model_id = Some(model_id.into());
        self
    }

    pub fn without_fallback_model(mut self) -> Self {
        self.fallback_model_id = None;
        self
    }

    pub fn with_models_dir(mut self, models_dir: impl Into<PathBuf>) -> Self {
        self.models_dir = Some(models_dir.into());
        self
    }

    pub fn with_model_path(mut self, model_path: impl Into<PathBuf>) -> Self {
        self.model_path = Some(model_path.into());
        self
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn descriptor(&self) -> &'static AgeEstimatorDescriptor {
        &PLANNED_AGE_ESTIMATOR
    }

    pub fn worker_request(&self, image_path: &Path, model_id: &str) -> WorkerRequest {
        let absolute = if image_path.is_absolute() {
            image_path.to_path_buf()
        } else {
            std::env::current_dir()
                .map(|cwd| cwd.join(image_path))
                .unwrap_or_else(|_| image_path.to_path_buf())
        };
        let mut parameters =
            BTreeMap::from([("model_id".to_owned(), Value::String(model_id.to_owned()))]);
        if let Some(models_dir) = &self.models_dir {
            parameters.insert(
                "models_dir".into(),
                Value::String(models_dir.to_string_lossy().into_owned()),
            );
        }
        if let Some(model_path) = &self.model_path {
            parameters.insert(
                "model_path".into(),
                Value::String(model_path.to_string_lossy().into_owned()),
            );
        }
        WorkerRequest {
            operation: AGE_ESTIMATE_OPERATION.into(),
            model_id: Some(model_id.to_owned()),
            input: serde_json::json!({ "image_path": absolute.to_string_lossy() }),
            parameters,
        }
    }

    fn command_program_and_args(&self) -> (PathBuf, Vec<String>) {
        let bare_python = self.spec.program.components().count() == 1
            && matches!(
                self.spec.program.to_str(),
                Some("python3" | "python" | "python3.exe" | "python.exe")
            );
        if bare_python {
            if let Ok(resolved) = resolve_python_for_worker("images") {
                let mut args = resolved.prefix_args;
                args.extend(self.spec.args.iter().cloned());
                return (resolved.program, args);
            }
        }
        (self.spec.program.clone(), self.spec.args.clone())
    }

    fn spawn_persistent_worker(&self) -> Result<PersistentAgeWorker> {
        let (program, args) = self.command_program_and_args();
        let mut command = Command::new(program);
        command
            .args(args)
            .envs(&self.spec.env)
            .env("PYTHONUTF8", "1")
            .env("PYTHONIOENCODING", "utf-8")
            .env("MEAIS_WORKER_KEEP_ALIVE", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        if let Some(models_dir) = &self.models_dir {
            command.env("MEAIS_MODELS_DIR", models_dir);
        }
        if let Some(current_dir) = &self.spec.current_dir {
            command.current_dir(current_dir);
        }
        let mut child = command
            .spawn()
            .map_err(|_| ImagesError::AgeEstimatorUnavailable)?;
        let stdin = child
            .stdin
            .take()
            .ok_or(ImagesError::AgeEstimatorUnavailable)?;
        let stdout = child
            .stdout
            .take()
            .ok_or(ImagesError::AgeEstimatorUnavailable)?;
        let (sender, lines) = std_mpsc::channel();
        thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let done = sender.send(line).is_err();
                if done {
                    break;
                }
            }
        });
        Ok(PersistentAgeWorker {
            child,
            stdin,
            lines,
        })
    }

    fn request_assessment(&self, image_path: &Path, model_id: &str) -> Result<ImageAgeAssessment> {
        let request = self.worker_request(image_path, model_id);
        let envelope = WorkerEnvelope::request(request);
        let line = envelope
            .to_json_line()
            .map_err(|_| ImagesError::AgeEstimatorUnavailable)?;
        let deadline = Instant::now() + self.timeout;
        let mut guard = self
            .worker
            .lock()
            .map_err(|_| ImagesError::AgeEstimatorUnavailable)?;

        for attempt in 0..2 {
            let alive = matches!(
                guard.as_mut().map(|worker| worker.child.try_wait()),
                Some(Ok(None))
            );
            if !alive {
                guard.take();
                *guard = Some(self.spawn_persistent_worker()?);
            }
            let worker = guard.as_mut().expect("persistent age worker spawned");
            match self.read_worker_outcome(worker, &line, envelope.request_id, deadline) {
                Ok(output) => return parse_age_assessment(&output),
                Err(AgeExchangeError::Rejected) => {
                    return Err(ImagesError::AgeEstimatorUnavailable);
                }
                Err(AgeExchangeError::Transport) => {
                    guard.take();
                    if attempt == 0 {
                        continue;
                    }
                }
            }
        }
        Err(ImagesError::AgeEstimatorUnavailable)
    }

    fn read_worker_outcome(
        &self,
        worker: &mut PersistentAgeWorker,
        line: &str,
        expected_request_id: uuid::Uuid,
        deadline: Instant,
    ) -> std::result::Result<Value, AgeExchangeError> {
        if worker
            .stdin
            .write_all(line.as_bytes())
            .and_then(|_| worker.stdin.write_all(b"\n"))
            .and_then(|_| worker.stdin.flush())
            .is_err()
        {
            return Err(AgeExchangeError::Transport);
        }

        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(AgeExchangeError::Transport);
            }
            match worker.lines.recv_timeout(remaining) {
                Ok(Ok(line)) => {
                    let envelope = WorkerEnvelope::from_json_line(&line)
                        .map_err(|_| AgeExchangeError::Transport)?;
                    if envelope.request_id != expected_request_id {
                        return Err(AgeExchangeError::Transport);
                    }
                    match envelope.message {
                        WorkerMessage::Progress(_) | WorkerMessage::Log(_) => {}
                        WorkerMessage::Result(result) => return Ok(result.output),
                        WorkerMessage::Error(_)
                        | WorkerMessage::Cancel(_)
                        | WorkerMessage::Request(_) => {
                            return Err(AgeExchangeError::Rejected);
                        }
                    }
                }
                Ok(Err(_)) | Err(std_mpsc::RecvTimeoutError::Timeout) => {
                    return Err(AgeExchangeError::Transport);
                }
                Err(std_mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(AgeExchangeError::Transport);
                }
            }
        }
    }
}

impl AgeEstimator for WorkerAgeEstimator {
    fn assess_image(&self, image_path: &Path) -> Result<ImageAgeAssessment> {
        match self.request_assessment(image_path, &self.model_id) {
            Ok(assessment) => Ok(assessment),
            Err(ImagesError::AgeEstimatorUnavailable) => {
                if let Some(fallback) = self
                    .fallback_model_id
                    .as_deref()
                    .filter(|fallback| *fallback != self.model_id)
                {
                    if let Ok(assessment) = self.request_assessment(image_path, fallback) {
                        return Ok(assessment);
                    }
                }
                Err(ImagesError::AgeEstimatorUnavailable)
            }
            Err(error) => Err(error),
        }
    }
}

fn parse_age_assessment(output: &Value) -> Result<ImageAgeAssessment> {
    let estimated_age = output
        .get("estimated_age")
        .and_then(Value::as_f64)
        .filter(|age| age.is_finite() && *age >= 0.0)
        .map(|age| age as f32)
        .filter(|age| age.is_finite())
        .ok_or(ImagesError::AgeEstimatorUnavailable)?;
    let confidence = output
        .get("confidence")
        .and_then(Value::as_f64)
        .filter(|confidence| confidence.is_finite() && (0.0..=1.0).contains(confidence))
        .map(|confidence| confidence as f32)
        .ok_or(ImagesError::AgeEstimatorUnavailable)?;
    let assessment = ImageAgeAssessment::person(estimated_age, confidence);
    assessment
        .validate()
        .map_err(|_| ImagesError::AgeEstimatorUnavailable)?;
    Ok(assessment)
}

fn perceived_age_threshold(declared_age: Option<u8>) -> Result<(f32, bool)> {
    match declared_age {
        Some(0..=17) => Err(ImagesError::invalid_input(
            "model age",
            "declared model age must be at least 18 in sexual context",
        )),
        Some(18..=24) | None => Ok((16.0, true)),
        Some(25..=u8::MAX) => Ok((18.0, false)),
    }
}

pub fn validate_declared_age(context: AdultContext, declared_age: Option<u8>) -> Result<()> {
    if context.is_sexual() {
        perceived_age_threshold(declared_age).map(|_| ())
    } else {
        Ok(())
    }
}

pub fn evaluate_assessment(
    context: AdultContext,
    assessment: &ImageAgeAssessment,
    declared_age: Option<u8>,
) -> Result<ContentPolicyDecision> {
    assessment.validate()?;
    if context.is_sexual() {
        let (threshold, inclusive) = perceived_age_threshold(declared_age)?;
        if assessment.person_present {
            if let Some(age) = assessment.perceived_age_years {
                let blocked = if inclusive {
                    age <= threshold
                } else {
                    age < threshold
                };
                if blocked {
                    return Ok(ContentPolicyDecision::BlockedUnder18 {
                        perceived_age_years: age,
                    });
                }
            }
        }
    }
    Ok(ContentPolicyDecision::Allowed)
}

pub fn evaluate_image(
    context: AdultContext,
    image_path: &Path,
    estimator: &dyn AgeEstimator,
    declared_age: Option<u8>,
) -> Result<ContentPolicyDecision> {
    if !context.is_sexual() {
        return Ok(ContentPolicyDecision::Allowed);
    }
    validate_declared_age(context, declared_age)?;
    let assessment = estimator.assess_image(image_path)?;
    evaluate_assessment(context, &assessment, declared_age)
}

pub fn ensure_image_allowed(
    context: AdultContext,
    image_path: &Path,
    estimator: &dyn AgeEstimator,
    declared_age: Option<u8>,
) -> Result<()> {
    evaluate_image(context, image_path, estimator, declared_age)?.ensure_allowed()
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    #[cfg(unix)]
    use std::path::PathBuf;

    use meais_core::worker::{WorkerEnvelope, WorkerMessage, WorkerSpec};
    use serde_json::{json, Value};

    #[cfg(unix)]
    use super::DEFAULT_AGE_MODEL_ID;
    use super::{
        ensure_image_allowed, evaluate_assessment, parse_age_assessment, AdultContext,
        AgeEstimator, ContentPolicyDecision, FailClosedAgeEstimator, ImageAgeAssessment,
        WorkerAgeEstimator, AGE_ESTIMATE_OPERATION,
    };
    use crate::ImagesError;

    fn decision(perceived_age: f32, declared_age: Option<u8>) -> ContentPolicyDecision {
        evaluate_assessment(
            AdultContext::Sexual,
            &ImageAgeAssessment::person(perceived_age, 0.75),
            declared_age,
        )
        .expect("valid assessment")
    }

    #[test]
    fn only_sexual_context_applies_the_age_threshold() {
        let assessment = ImageAgeAssessment::person(12.0, 0.98);
        assert_eq!(
            evaluate_assessment(AdultContext::General, &assessment, None)
                .expect("valid assessment"),
            ContentPolicyDecision::Allowed
        );
        assert_eq!(
            decision(12.0, None),
            ContentPolicyDecision::BlockedUnder18 {
                perceived_age_years: 12.0
            }
        );
    }

    #[test]
    fn undeclared_age_blocks_sixteen_and_younger() {
        assert!(!decision(16.0, None).is_allowed());
        assert!(decision(16.5, None).is_allowed());
    }

    #[test]
    fn declared_age_levels_use_their_boundaries() {
        for (declared_age, blocked, allowed) in [
            (Some(18), 16.0, 16.5),
            (Some(20), 16.0, 16.5),
            (Some(24), 16.0, 16.5),
            (Some(25), 17.9, 18.0),
            (Some(40), 17.9, 18.0),
        ] {
            assert!(!decision(blocked, declared_age).is_allowed());
            assert!(decision(allowed, declared_age).is_allowed());
        }
    }

    #[test]
    fn declared_age_under_eighteen_is_rejected_only_in_sexual_context() {
        let assessment = ImageAgeAssessment::no_person(0.99);
        for declared_age in [0, 17] {
            assert!(
                evaluate_assessment(AdultContext::Sexual, &assessment, Some(declared_age)).is_err()
            );
            assert_eq!(
                evaluate_assessment(AdultContext::General, &assessment, Some(declared_age))
                    .expect("general context ignores declared age"),
                ContentPolicyDecision::Allowed
            );
        }
    }

    #[test]
    fn images_without_people_are_allowed() {
        let decision = evaluate_assessment(
            AdultContext::Sexual,
            &ImageAgeAssessment::no_person(0.99),
            Some(20),
        )
        .expect("valid assessment");
        assert_eq!(decision, ContentPolicyDecision::Allowed);
    }

    #[test]
    fn missing_age_for_a_person_fails_closed() {
        let assessment = ImageAgeAssessment {
            person_present: true,
            perceived_age_years: None,
            confidence: 0.9,
        };
        assert!(matches!(
            evaluate_assessment(AdultContext::Sexual, &assessment, None),
            Err(ImagesError::InvalidAgeAssessment(_))
        ));
    }

    #[test]
    fn unavailable_estimator_fails_closed_only_for_sexual_context() {
        let estimator = FailClosedAgeEstimator;
        let path = Path::new("image.webp");
        assert!(matches!(
            ensure_image_allowed(AdultContext::Sexual, path, &estimator, None),
            Err(ImagesError::AgeEstimatorUnavailable)
        ));
        ensure_image_allowed(AdultContext::General, path, &estimator, None)
            .expect("general context does not invoke the estimator");
    }

    fn worker_result_line(output: Value) -> String {
        let envelope = WorkerEnvelope::request(
            WorkerAgeEstimator::default().worker_request(Path::new("photo.webp"), "mivolo-v2"),
        );
        format!(
            "{{\"protocol\":\"meais-worker/1\",\"request_id\":\"{}\",\"timestamp\":\"2026-12-23T00:00:00.000Z\",\"type\":\"result\",\"payload\":{{\"output\":{},\"artifacts\":[]}}}}",
            envelope.request_id,
            serde_json::to_string(&output).expect("output JSON")
        )
    }

    #[test]
    fn parses_real_worker_response_for_adult_and_underage_assessments() {
        for (estimated_age, confidence, declared_age, expected_allowed) in [
            (32.75, 0.93, None, true),
            (18.4, 0.88, Some(25), true),
            (14.25, 0.96, None, false),
            (17.9, 0.79, Some(30), false),
        ] {
            let line = worker_result_line(json!({
                "estimated_age": estimated_age,
                "confidence": confidence,
                "engine": "onnxruntime",
                "provider": "CPUExecutionProvider",
                "model_id": "mivolo-v2"
            }));
            let envelope = WorkerEnvelope::from_json_line(&line).expect("valid envelope");
            let WorkerMessage::Result(result) = envelope.message else {
                panic!("expected result message");
            };
            let assessment = parse_age_assessment(&result.output).expect("valid assessment");
            assert!(assessment.person_present);
            assert!(assessment
                .perceived_age_years
                .is_some_and(|age| (age - estimated_age as f32).abs() < 1e-4));
            assert!((assessment.confidence - confidence as f32).abs() < 1e-4);
            let decision = evaluate_assessment(AdultContext::Sexual, &assessment, declared_age)
                .expect("policy evaluation");
            assert_eq!(
                decision.is_allowed(),
                expected_allowed,
                "age {estimated_age} declared {declared_age:?}"
            );
        }
    }

    #[test]
    fn invalid_or_non_finite_worker_payloads_fail_closed() {
        for payload in [
            json!({"confidence": 0.9}),
            json!({"estimated_age": "NaN", "confidence": 0.9}),
            json!({"estimated_age": -3.0, "confidence": 0.9}),
            json!({"estimated_age": null, "confidence": 0.9}),
            json!({"estimated_age": 30.0}),
            json!({"estimated_age": 30.0, "confidence": 1.5}),
            json!({"estimated_age": 30.0, "confidence": -0.1}),
            json!(null),
            json!("not an object"),
        ] {
            assert!(matches!(
                parse_age_assessment(&payload),
                Err(ImagesError::AgeEstimatorUnavailable)
            ));
        }
        assert!(WorkerEnvelope::from_json_line("not valid json").is_err());
        let overflowing = r#"{"estimated_age":1e999,"confidence":0.5}"#;
        assert!(serde_json::from_str::<Value>(overflowing)
            .map(|value| parse_age_assessment(&value).is_err())
            .unwrap_or(true));
    }

    #[test]
    fn worker_request_uses_forgecraft_operation_and_model_parameters() {
        let estimator = WorkerAgeEstimator::new(WorkerSpec::new("python3"))
            .with_model_id("custom-age")
            .with_models_dir("/models")
            .with_model_path("/models/custom-age/age.onnx");
        assert_eq!(estimator.model_id(), "custom-age");
        let request = estimator.worker_request(Path::new("in.png"), estimator.model_id());
        assert_eq!(request.operation, AGE_ESTIMATE_OPERATION);
        assert_eq!(request.model_id.as_deref(), Some("custom-age"));
        assert_eq!(
            request.parameters.get("model_id").and_then(Value::as_str),
            Some("custom-age")
        );
        assert_eq!(
            request.parameters.get("models_dir").and_then(Value::as_str),
            Some("/models")
        );
        assert_eq!(
            request.parameters.get("model_path").and_then(Value::as_str),
            Some("/models/custom-age/age.onnx")
        );
        let image_path = request.input["image_path"]
            .as_str()
            .expect("image_path string");
        assert!(Path::new(image_path).is_absolute());
        assert!(image_path.ends_with("in.png"));
    }

    #[cfg(unix)]
    fn fake_worker_script(directory: &Path, name: &str, script_body: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let path = directory.join(name);
        std::fs::write(&path, format!("#!/bin/sh\n{script_body}\n")).expect("write script");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
            .expect("chmod script");
        path
    }

    #[cfg(unix)]
    fn fake_estimator(script: PathBuf) -> WorkerAgeEstimator {
        WorkerAgeEstimator::new(WorkerSpec::new(script))
            .with_timeout(std::time::Duration::from_secs(15))
    }

    #[cfg(unix)]
    #[test]
    fn worker_estimator_reads_assessment_from_json_lines_worker() {
        let directory = tempfile::tempdir().expect("tempdir");
        let script = fake_worker_script(
            directory.path(),
            "happy.sh",
            r#"
IFS= read -r line || exit 2
request_id=$(printf '%s' "$line" | sed -n 's/.*"request_id":"\([^"]*\)".*/\1/p')
printf '%s\n' "{\"protocol\":\"meais-worker/1\",\"request_id\":\"$request_id\",\"timestamp\":\"2026-12-23T00:00:00.000Z\",\"type\":\"progress\",\"payload\":{\"fraction\":0.5,\"stage\":\"estimating\"}}"
printf '%s\n' "{\"protocol\":\"meais-worker/1\",\"request_id\":\"$request_id\",\"timestamp\":\"2026-12-23T00:00:00.000Z\",\"type\":\"result\",\"payload\":{\"output\":{\"estimated_age\":41.2,\"confidence\":0.87},\"artifacts\":[]}}"
"#,
        );
        let estimator = fake_estimator(script);
        let assessment = estimator
            .assess_image(Path::new("adult.png"))
            .expect("adult assessment from worker");
        assert_eq!(assessment, ImageAgeAssessment::person(41.2, 0.87));
        assert!(ensure_image_allowed(
            AdultContext::Sexual,
            Path::new("adult.png"),
            &estimator,
            None
        )
        .is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn worker_estimator_fails_closed_on_error_invalid_json_and_bad_age() {
        let directory = tempfile::tempdir().expect("tempdir");
        let cases = [
            (
                "worker-error.sh",
                r#"
IFS= read -r line || exit 2
request_id=$(printf '%s' "$line" | sed -n 's/.*"request_id":"\([^"]*\)".*/\1/p')
printf '%s\n' "{\"protocol\":\"meais-worker/1\",\"request_id\":\"$request_id\",\"timestamp\":\"2026-12-23T00:00:00.000Z\",\"type\":\"error\",\"payload\":{\"code\":\"domain_error\",\"message\":\"age estimator model is unavailable: an ONNX model file and onnxruntime are required\",\"retryable\":false}}"
exit 10
"#,
            ),
            (
                "invalid-json.sh",
                "IFS= read -r line || exit 2\necho 'this is not valid json'\n",
            ),
            (
                "non-finite-age.sh",
                r#"
IFS= read -r line || exit 2
request_id=$(printf '%s' "$line" | sed -n 's/.*"request_id":"\([^"]*\)".*/\1/p')
printf '%s\n' "{\"protocol\":\"meais-worker/1\",\"request_id\":\"$request_id\",\"timestamp\":\"2026-12-23T00:00:00.000Z\",\"type\":\"result\",\"payload\":{\"output\":{\"estimated_age\":\"NaN\",\"confidence\":0.9},\"artifacts\":[]}}"
"#,
            ),
            (
                "wrong-request-id.sh",
                r#"
IFS= read -r line || exit 2
printf '%s\n' '{"protocol":"meais-worker/1","request_id":"11111111-1111-1111-1111-111111111111","timestamp":"2026-12-23T00:00:00.000Z","type":"result","payload":{"output":{"estimated_age":35,"confidence":0.9},"artifacts":[]}}'
"#,
            ),
        ];
        for (name, body) in cases {
            let script = fake_worker_script(directory.path(), name, body);
            let estimator = fake_estimator(script).without_fallback_model();
            assert!(matches!(
                estimator.assess_image(Path::new("image.png")),
                Err(ImagesError::AgeEstimatorUnavailable)
            ));
            assert!(matches!(
                ensure_image_allowed(
                    AdultContext::Sexual,
                    Path::new("image.png"),
                    &estimator,
                    None
                ),
                Err(ImagesError::AgeEstimatorUnavailable)
            ));
            ensure_image_allowed(
                AdultContext::General,
                Path::new("image.png"),
                &estimator,
                None,
            )
            .expect("general context does not invoke age estimator");
        }
    }

    #[cfg(unix)]
    #[test]
    fn worker_estimator_falls_back_to_secondary_model_on_unavailable_primary() {
        let directory = tempfile::tempdir().expect("tempdir");
        let log = directory.path().join("requests.log");
        let script = fake_worker_script(
            directory.path(),
            "fallback.sh",
            &format!(
                r#"
IFS= read -r line || exit 2
printf '%s\n' "$line" >> "{}"
request_id=$(printf '%s' "$line" | sed -n 's/.*"request_id":"\([^"]*\)".*/\1/p')
case "$line" in
  *mirror-fairface-age-image-detection*)
    printf '%s\n' "{{\"protocol\":\"meais-worker/1\",\"request_id\":\"$request_id\",\"timestamp\":\"2026-12-23T00:00:00.000Z\",\"type\":\"result\",\"payload\":{{\"output\":{{\"estimated_age\":27.0,\"confidence\":0.8}},\"artifacts\":[]}}}}"
    ;;
  *)
    printf '%s\n' "{{\"protocol\":\"meais-worker/1\",\"request_id\":\"$request_id\",\"timestamp\":\"2026-12-23T00:00:00.000Z\",\"type\":\"error\",\"payload\":{{\"code\":\"domain_error\",\"message\":\"ONNX model missing\",\"retryable\":false}}}}"
    exit 10
    ;;
esac
"#,
                log.display()
            ),
        );
        let estimator = fake_estimator(script);
        let assessment = estimator
            .assess_image(Path::new("image.png"))
            .expect("fallback model succeeds");
        assert_eq!(assessment, ImageAgeAssessment::person(27.0, 0.8));
        let requests = std::fs::read_to_string(&log).expect("logged requests");
        assert_eq!(requests.lines().count(), 2);
        assert_eq!(DEFAULT_AGE_MODEL_ID, "mivolo-v2");
    }

    #[test]
    fn missing_python_and_missing_worker_script_fail_closed() {
        let missing_python = WorkerAgeEstimator::new(WorkerSpec::new(
            "/nonexistent-mea-is-python/python3-does-not-exist",
        ))
        .without_fallback_model()
        .with_timeout(std::time::Duration::from_secs(5));
        assert!(matches!(
            missing_python.assess_image(Path::new("photo.png")),
            Err(ImagesError::AgeEstimatorUnavailable)
        ));

        let missing_script = WorkerAgeEstimator::from_worker_script(
            "/nonexistent-mea-is-workers/images_worker_missing.py",
        )
        .without_fallback_model()
        .with_timeout(std::time::Duration::from_secs(30));
        assert!(matches!(
            missing_script.assess_image(Path::new("photo.png")),
            Err(ImagesError::AgeEstimatorUnavailable)
        ));
    }

    #[cfg(unix)]
    #[test]
    fn worker_estimator_reuses_persistent_worker_across_assessments() {
        let directory = tempfile::tempdir().expect("tempdir");
        let pid_log = directory.path().join("pids.log");
        let script = fake_worker_script(
            directory.path(),
            "persistent.sh",
            &format!(
                r#"
count=0
while IFS= read -r line; do
  count=$((count + 1))
  if [ "$count" -eq 1 ]; then echo $$ >> "{}"; fi
  request_id=$(printf '%s' "$line" | sed -n 's/.*"request_id":"\([^"]*\)".*/\1/p')
  printf '%s\n' "{{\"protocol\":\"meais-worker/1\",\"request_id\":\"$request_id\",\"timestamp\":\"2026-12-23T00:00:00.000Z\",\"type\":\"result\",\"payload\":{{\"output\":{{\"estimated_age\":$((30 + count)),\"confidence\":0.9}},\"artifacts\":[]}}}}"
done
"#,
                pid_log.display()
            ),
        );
        let estimator = fake_estimator(script).without_fallback_model();
        let first = estimator
            .assess_image(Path::new("one.png"))
            .expect("first assessment");
        let second = estimator
            .assess_image(Path::new("two.png"))
            .expect("second assessment");
        assert_eq!(first.perceived_age_years, Some(31.0));
        assert_eq!(second.perceived_age_years, Some(32.0));
        drop(estimator);
        let pids = std::fs::read_to_string(&pid_log).expect("pid log");
        assert_eq!(pids.lines().count(), 1, "expected a single worker process");
    }

    #[test]
    fn real_images_worker_without_onnx_model_fails_closed() {
        let models = tempfile::tempdir().expect("tempdir");
        let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../workers/images_worker.py");
        assert!(script.is_file());
        let estimator = WorkerAgeEstimator::from_worker_script(script)
            .with_models_dir(models.path())
            .with_timeout(std::time::Duration::from_secs(60));
        assert!(matches!(
            estimator.assess_image(Path::new("photo.png")),
            Err(ImagesError::AgeEstimatorUnavailable)
        ));
        assert!(matches!(
            ensure_image_allowed(
                AdultContext::Sexual,
                Path::new("photo.png"),
                &estimator,
                Some(25)
            ),
            Err(ImagesError::AgeEstimatorUnavailable)
        ));
    }
}
