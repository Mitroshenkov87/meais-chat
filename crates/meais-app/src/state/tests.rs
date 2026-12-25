use super::ImagesViewState;
#[test]
fn background_task_reports_pending_ready_and_disconnected_transitions() {
    use super::{BackgroundTask, TaskPoll};

    let (sender, receiver) = std::sync::mpsc::channel();
    let task = BackgroundTask { receiver };
    assert_eq!(task.poll(), TaskPoll::Pending);
    sender.send(42).expect("send value");
    assert_eq!(task.poll(), TaskPoll::Ready(42));
    assert_eq!(task.poll(), TaskPoll::Pending);
    drop(sender);
    assert_eq!(task.poll(), TaskPoll::Disconnected);

    let runtime = tokio::runtime::Runtime::new().expect("runtime");
    let runtime_task = BackgroundTask::from_runtime(&runtime, async { "done".to_owned() });
    for _ in 0..1_000 {
        if let TaskPoll::Ready(value) = runtime_task.poll() {
            assert_eq!(value, "done");
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    panic!("runtime background task did not complete");
}

#[test]
fn viewer_scan_and_inspection_decode_off_the_calling_thread() {
    use super::ViewerViewState;

    let directory = tempfile::tempdir().expect("temp dir");
    for index in 0..3u8 {
        let image =
            image::RgbaImage::from_pixel(64, 48, image::Rgba([40 + index * 50, 100, 180, 255]));
        image
            .save(directory.path().join(format!("photo-{index}.png")))
            .expect("save png");
    }
    std::fs::write(directory.path().join("notes.txt"), b"not an image").expect("txt");

    let mut viewer = ViewerViewState::default();
    let started = std::time::Instant::now();
    viewer.open_folder(directory.path().to_path_buf());
    assert!(started.elapsed() < std::time::Duration::from_millis(500));
    assert!(viewer.scanning);

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while viewer.poll_background() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert!(!viewer.scanning);
    assert!(!viewer.inspecting);
    let index = viewer.index.as_ref().expect("folder index");
    assert_eq!(index.visible_len(), 3);
    assert!(viewer.metadata.is_some());
    assert_eq!(
        viewer.histogram.as_ref().map(|h| h.total_pixels),
        Some(64 * 48)
    );

    let target = directory.path().join("photo-2.png");
    viewer.open_asset(&target);
    assert_eq!(viewer.selected_path().as_deref(), Some(target.as_path()));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while viewer.poll_background() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert_eq!(
        viewer.histogram.as_ref().map(|h| h.total_pixels),
        Some(64 * 48)
    );
    assert!(viewer.metadata.as_ref().and_then(|m| m.format).is_some());
}

#[test]
fn lora_studio_dataset_scan_updates_state_after_background_completion() {
    let directory = tempfile::tempdir().expect("temp dir");
    for index in 0..5u8 {
        let image = image::RgbaImage::from_pixel(96, 96, image::Rgba([index * 40, 120, 200, 255]));
        image
            .save(directory.path().join(format!("img-{index}.png")))
            .expect("save png");
    }

    let mut images = ImagesViewState::default();
    images.training.dataset_mode = meais_images::forge::DatasetMode::Expert;
    images.set_lora_studio_dataset_root(directory.path().to_path_buf());
    images.scan_lora_studio_dataset();
    assert!(images.dataset_scanning);
    assert!(images.dataset.is_none());

    for _ in 0..5_000 {
        images.poll_dataset_scan();
        if !images.dataset_scanning {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert!(!images.dataset_scanning);
    assert_eq!(
        images.dataset.as_ref().map(|d| d.entries.len()),
        Some(5),
        "notice: {:?}",
        images.notice
    );
    assert_eq!(images.notice.as_deref(), Some("Scanned 5 dataset images"));
    assert!(images.captions.is_some());
}

#[test]
fn model_checksum_verification_runs_via_background_polling() {
    use super::ModelsViewState;
    use meais_core::MeaisPaths;

    let directory = tempfile::tempdir().expect("temp dir");
    let paths = MeaisPaths::from_home(directory.path().join("home"));
    let model_dir = paths.models().join("test-model");
    std::fs::create_dir_all(&model_dir).expect("model dir");
    std::fs::write(model_dir.join("weights.gguf"), b"hello world").expect("weights");
    std::fs::write(
        model_dir.join("meais-model.json"),
        serde_json::json!({
            "schema": "meais-model/1",
            "id": "test-model",
            "name": "Test model",
            "version": "1",
            "kind": "llm",
            "license": {"spdx": "MIT"},
            "files": [{
                "path": "weights.gguf",
                "sha256": "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9",
                "size_bytes": 11,
                "required": true
            }]
        })
        .to_string(),
    )
    .expect("descriptor");

    let runtime = tokio::runtime::Runtime::new().expect("runtime");
    let mut models = ModelsViewState::new(&paths);
    models.verify_requested = Some("test-model".into());
    models.poll_verification(&runtime);
    assert!(models.verify_requested.is_none());
    let wait_for_message = |models: &mut ModelsViewState| {
        for _ in 0..5_000 {
            models.poll_verification(&runtime);
            if !models.verification_running() {
                return models.verification.get("test-model").cloned();
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        None
    };
    assert_eq!(
        wait_for_message(&mut models).as_deref(),
        Some("Manifest valid · 1 required checksums verified")
    );

    std::fs::write(model_dir.join("weights.gguf"), b"tampered").expect("tamper weights");
    models.verify_requested = Some("test-model".into());
    let result = wait_for_message(&mut models);
    assert!(
        result
            .as_deref()
            .is_some_and(|message| message.starts_with("Verification failed: Checksum mismatch")),
        "unexpected verification result: {result:?}"
    );
}

#[test]
fn viewer_defaults_to_webp_for_new_image_outputs() {
    let state = super::ViewerViewState::default();
    assert_eq!(
        state.enlarge_format,
        meais_viewer::EnlargeOutputFormat::Webp
    );
    assert_eq!(state.batch.encoder.format, meais_viewer::MediaFormat::Webp);
    assert!(state.enlarge_output.ends_with(".webp"));
    assert!(state.clarity_output.ends_with(".webp"));
}

#[test]
fn viewer_actions_queue_live_jobs() {
    use super::ViewerViewState;
    use meais_viewer::browser::{FolderEntry, FolderIndex};

    let directory = tempfile::tempdir().expect("temp dir");
    let input = directory.path().join("source.png");
    image::RgbaImage::from_pixel(8, 8, image::Rgba([12, 24, 48, 255]))
        .save(&input)
        .expect("save png");

    let mut state = ViewerViewState::default();
    let mut jobs = crate::jobs::JobsState::default();
    state.start_enlarge(&mut jobs);
    assert_eq!(state.notice.as_deref(), Some("Select an image first"));
    state.start_clarity(&mut jobs);
    assert_eq!(state.notice.as_deref(), Some("Select an image first"));

    let entry = FolderEntry::from_path(input, false).expect("folder entry");
    let mut index = FolderIndex::from_entries(directory.path().to_path_buf(), vec![entry]);
    index.select(0);
    state.index = Some(index);
    let enlarge_out = directory.path().join("enlarged-out.webp");
    let clarity_out = directory.path().join("clarity-out.webp");
    state.enlarge_output = enlarge_out.to_string_lossy().into_owned();
    state.clarity_output = clarity_out.to_string_lossy().into_owned();

    assert!(state.enlarge_request().is_ok());
    assert_eq!(
        state.enlarge_format,
        meais_viewer::EnlargeOutputFormat::Webp
    );
    assert!(state.clarity_request().is_ok());
    state.start_enlarge(&mut jobs);
    assert!(jobs.viewer.pending.is_some());
    assert!(state
        .notice
        .as_deref()
        .is_some_and(|notice| notice.starts_with("Enlarge queued")));
    state.start_enlarge(&mut jobs);
    assert_eq!(
        state.notice.as_deref(),
        Some("A Viewer job is already running")
    );
    if let Some(crate::jobs::ViewerJobRequest::Enlarge(request)) = jobs.viewer.pending.take() {
        assert_eq!(request.output_path, enlarge_out);
    } else {
        panic!("expected enlarge job");
    }

    jobs.viewer.progress = None;
    jobs = crate::jobs::JobsState::default();
    state.start_clarity(&mut jobs);
    if let Some(crate::jobs::ViewerJobRequest::Clarity(request)) = jobs.viewer.pending.take() {
        assert_eq!(request.output_path, clarity_out);
    } else {
        panic!("expected clarity job");
    }
    assert!(state
        .notice
        .as_deref()
        .is_some_and(|notice| notice.starts_with("Clarity queued")));

    jobs.viewer.progress = None;
    jobs = crate::jobs::JobsState::default();
    state.batch.output_directory = directory.path().join("batch-out");
    state.batch.dry_run = false;
    state.start_batch(&mut jobs);
    assert!(matches!(
        jobs.viewer.pending,
        Some(crate::jobs::ViewerJobRequest::Batch(_))
    ));
    assert!(state
        .notice
        .as_deref()
        .is_some_and(|notice| notice.starts_with("Batch conversion queued")));
    assert!(!state.batch.output_directory.exists());
}

#[test]
fn books_narration_and_assembly_queue_live_jobs() {
    use meais_books::audiobook::model::AudioSegmentRef;

    let directory = tempfile::tempdir().expect("temp dir");
    let source = directory.path().join("book.txt");
    std::fs::write(
        &source,
        "Chapter One\n\nA paragraph for narration preview.\n",
    )
    .expect("write txt");
    let output = directory.path().join("audiobook.m4b");

    let paths = meais_core::MeaisPaths::from_home(directory.path().join("home"));
    let mut state = super::BooksViewState {
        source_path: source.to_string_lossy().into_owned(),
        audiobook_output: output.to_string_lossy().into_owned(),
        ..super::BooksViewState::new(&paths)
    };
    state.load_book();
    let book = state.book.as_mut().expect("book ingested");
    book.chapters[0].audio = Some(AudioSegmentRef::new("chapter.wav", 2000, 24_000, 1));
    state.selected_voice = Some(uuid::Uuid::new_v4());
    state.selected_chapter = 0;

    let mut jobs = crate::jobs::JobsState::default();
    state.start_queue_chapter(&mut jobs);
    assert!(!state.narration_queue.is_empty());
    assert!(jobs.books.is_running());
    assert!(matches!(
        jobs.books.pending,
        Some(crate::jobs::BooksJobRequest::Narration { .. })
    ));
    jobs.books.pending = None;
    jobs.books
        .progress
        .as_mut()
        .expect("narration progress")
        .complete(std::time::Instant::now());
    state.book.as_mut().expect("book ingested").chapters[0].audio =
        Some(AudioSegmentRef::new("chapter.wav", 2000, 24_000, 1));

    state.start_assembly(&mut jobs);
    assert!(state.assembly.is_some());
    assert!(matches!(
        jobs.books.pending,
        Some(crate::jobs::BooksJobRequest::Assemble(_))
    ));
    assert!(jobs.books.is_running());
    assert!(!output.exists());
    assert!(!directory.path().join("segments").exists());
}

#[test]
fn canvas_plan_preview_states_no_image_was_generated() {
    let mut state = super::ImagesViewState::default();
    state.job.prompt = "A lighthouse at dusk".into();
    state.plan_canvas();
    assert!(state.last_canvas_plan.is_some());
    assert!(state.notice.as_deref().is_some_and(|notice| {
        notice.contains("plan preview only") && notice.contains("no image generated")
    }));
}

#[test]
fn lora_studio_output_folder_defaults_to_standard_library_and_resets_from_custom() {
    use meais_core::MeaisPaths;

    let directory = tempfile::tempdir().expect("temp dir");
    let paths = MeaisPaths::from_home(directory.path().join("home"));
    let mut state = super::ImagesViewState::default();
    state.training.output_directory.clear();
    state.ensure_lora_studio_storage(&paths);
    assert_eq!(
        state.training.output_directory,
        paths.models().join("loras")
    );
    assert!(!state.is_custom_lora_output(&paths));
    assert!(state
        .training
        .resolved_output_path()
        .starts_with(paths.models().join("loras")));

    state.set_lora_output_dir(directory.path().join("custom-out"));
    assert!(state.is_custom_lora_output(&paths));
    assert_eq!(
        state.training.resolved_output_path().parent(),
        Some(directory.path().join("custom-out").as_path())
    );

    state.reset_lora_output_to_default(&paths);
    assert!(!state.is_custom_lora_output(&paths));
}

#[test]
fn lora_name_and_notes_persist_into_config_and_manifest() {
    use meais_images::forge::{LoraManifest, LoraTrainingConfig};

    let directory = tempfile::tempdir().expect("temp dir");
    let mut config = LoraTrainingConfig::new(
        directory.path().join("dataset"),
        directory.path().join("output"),
    );
    config.lora_name = "Anna LoRA".into();
    config.lora_description = "Soft studio light, portrait style".into();
    let config_path = directory.path().join("training-config.json");
    config.save_to(&config_path).expect("save config");
    let loaded = LoraTrainingConfig::load_from(&config_path).expect("load config");
    assert_eq!(loaded.lora_name, "Anna LoRA");
    assert_eq!(loaded.lora_description, "Soft studio light, portrait style");

    let mut state = super::ImagesViewState::default();
    state.training = config;
    state.lora_name = "  Портрет Анны  ".into();
    state.lora_description = "  Мягкий свет  ".into();
    let job = state.prepare_training_job().expect("valid training job");
    assert_eq!(job.config.lora_name, "Портрет Анны");
    assert_eq!(job.config.lora_description, "Мягкий свет");
    let manifest = LoraManifest::read_for_lora(job.config.resolved_output_path())
        .expect("manifest written on training prep");
    assert_eq!(manifest.name, "Портрет Анны");
    assert_eq!(manifest.description, "Мягкий свет");
}

#[test]
fn canvas_prompt_improver_and_lora_selection_work_offline() {
    let mut state = super::ImagesViewState::default();
    assert!(!state.improve_canvas_prompt(false));
    assert_eq!(
        state.notice.as_deref(),
        Some("Write a few words describing the image first")
    );

    state.job.prompt = "A lighthouse at dusk".into();
    assert!(state.improve_canvas_prompt(false));
    assert!(state.job.prompt.contains("cinematic lighting"));
    assert_eq!(state.notice.as_deref(), Some("Prompt improved"));
    let enhanced = state.job.prompt.clone();
    assert!(!state.improve_canvas_prompt(false));
    assert_eq!(state.job.prompt, enhanced);

    state.select_canvas_lora(Some("anna-lora"));
    assert_eq!(state.selected_canvas_lora().as_deref(), Some("anna-lora"));
    assert!(state.job.validate().is_ok());
    state.select_canvas_lora(None);
    assert!(state.job.loras.is_empty());
}
