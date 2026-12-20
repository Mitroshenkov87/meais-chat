use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::MeaisPaths;

pub const CONTROL_SOCKET_FILE: &str = "gui-control.sock";
pub const CONTROL_ENDPOINT_FILE: &str = "gui-control.json";
pub const MAX_CONTROL_MESSAGE_BYTES: usize = 4 * 1024 * 1024;
pub const CONTROL_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControlRequest {
    pub command: String,
    #[serde(default)]
    pub args: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token: Option<String>,
}

impl ControlRequest {
    pub fn new(command: impl Into<String>, args: Value) -> Self {
        Self {
            command: command.into(),
            args,
            token: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ControlResponse {
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl ControlResponse {
    pub fn success(data: Value) -> Self {
        Self {
            ok: true,
            data: Some(data),
            error: None,
        }
    }

    pub fn error(error: impl Into<String>) -> Self {
        Self {
            ok: false,
            data: None,
            error: Some(error.into()),
        }
    }

    pub fn into_result(self) -> Result<Value, String> {
        if self.ok {
            Ok(self.data.unwrap_or(Value::Null))
        } else {
            Err(self
                .error
                .unwrap_or_else(|| "The GUI returned an unspecified error".into()))
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControlEndpoint {
    pub pid: u32,
    pub transport: String,
    pub address: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token: Option<String>,
}

impl ControlEndpoint {
    #[cfg(unix)]
    pub fn local(paths: &MeaisPaths) -> Self {
        Self {
            pid: std::process::id(),
            transport: "unix".into(),
            address: socket_path(paths).to_string_lossy().into_owned(),
            token: None,
        }
    }

    #[cfg(windows)]
    pub fn loopback(pid: u32, port: u16, token: String) -> Self {
        Self {
            pid,
            transport: "tcp-loopback".into(),
            address: format!("127.0.0.1:{port}"),
            token: Some(token),
        }
    }
}

pub fn socket_path(paths: &MeaisPaths) -> PathBuf {
    paths.runtime().join(CONTROL_SOCKET_FILE)
}

pub fn endpoint_path(paths: &MeaisPaths) -> PathBuf {
    paths.runtime().join(CONTROL_ENDPOINT_FILE)
}

pub fn read_endpoint(paths: &MeaisPaths) -> io::Result<ControlEndpoint> {
    let path = endpoint_path(paths);
    let bytes = fs::read(&path)?;
    serde_json::from_slice(&bytes).map_err(|error| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid GUI endpoint {}: {error}", path.display()),
        )
    })
}

pub fn write_endpoint(paths: &MeaisPaths, endpoint: &ControlEndpoint) -> io::Result<()> {
    paths.ensure_dirs().map_err(io::Error::other)?;
    let path = endpoint_path(paths);
    let temporary = path.with_extension(format!("json.{}.tmp", std::process::id()));
    let bytes = serde_json::to_vec_pretty(endpoint).map_err(io::Error::other)?;
    fs::write(&temporary, bytes)?;
    restrict_file(&temporary)?;
    fs::rename(&temporary, &path)?;
    restrict_file(&path)?;
    Ok(())
}

pub fn remove_endpoint(paths: &MeaisPaths, pid: u32) {
    let matches_process = read_endpoint(paths).is_ok_and(|endpoint| endpoint.pid == pid);
    if matches_process {
        let _ = fs::remove_file(endpoint_path(paths));
    }
}

#[cfg(unix)]
pub fn restrict_file(path: &Path) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o600))
}

#[cfg(windows)]
pub fn restrict_file(_path: &Path) -> io::Result<()> {
    Ok(())
}

pub fn parse_request(line: &str) -> Result<ControlRequest, String> {
    if line.trim().is_empty() {
        return Err("empty control request".into());
    }
    let request: ControlRequest =
        serde_json::from_str(line).map_err(|error| format!("invalid control request: {error}"))?;
    if request.command.trim().is_empty() {
        return Err("control request command must not be empty".into());
    }
    Ok(request)
}

pub fn read_message(stream: impl Read) -> io::Result<String> {
    let mut line = String::new();
    let read = BufReader::new(stream)
        .take((MAX_CONTROL_MESSAGE_BYTES + 1) as u64)
        .read_line(&mut line)?;
    if read == 0 {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "the GUI closed the control connection without a response",
        ));
    }
    if line.len() > MAX_CONTROL_MESSAGE_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "control message exceeds the 4 MiB limit",
        ));
    }
    Ok(line)
}

pub fn write_response(mut stream: impl Write, response: &ControlResponse) -> io::Result<()> {
    serde_json::to_writer(&mut stream, response).map_err(io::Error::other)?;
    stream.write_all(b"\n")?;
    stream.flush()
}

pub fn send(
    paths: &MeaisPaths,
    command: impl Into<String>,
    args: Value,
) -> io::Result<ControlResponse> {
    let endpoint = read_endpoint(paths)?;
    let mut request = ControlRequest::new(command, args);
    request.token = endpoint.token.clone();
    send_to_endpoint(&endpoint, &request)
}

#[cfg(unix)]
fn send_to_endpoint(
    endpoint: &ControlEndpoint,
    request: &ControlRequest,
) -> io::Result<ControlResponse> {
    use std::os::unix::net::UnixStream;

    if endpoint.transport != "unix" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unsupported GUI control transport",
        ));
    }
    let mut stream = UnixStream::connect(&endpoint.address)?;
    stream.set_read_timeout(Some(CONTROL_TIMEOUT))?;
    stream.set_write_timeout(Some(CONTROL_TIMEOUT))?;
    serde_json::to_writer(&mut stream, request).map_err(io::Error::other)?;
    stream.write_all(b"\n")?;
    stream.flush()?;
    let response = read_message(stream.try_clone()?)?;
    serde_json::from_str(&response).map_err(|error| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid GUI control response: {error}"),
        )
    })
}

#[cfg(windows)]
fn send_to_endpoint(
    endpoint: &ControlEndpoint,
    request: &ControlRequest,
) -> io::Result<ControlResponse> {
    use std::net::{SocketAddr, TcpStream};

    if endpoint.transport != "tcp-loopback" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unsupported GUI control transport",
        ));
    }
    let address: SocketAddr = endpoint.address.parse().map_err(|error| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid GUI address: {error}"),
        )
    })?;
    if !address.ip().is_loopback() {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "GUI control connections must use a loopback address",
        ));
    }
    let mut stream = TcpStream::connect_timeout(&address, CONTROL_TIMEOUT)?;
    stream.set_read_timeout(Some(CONTROL_TIMEOUT))?;
    stream.set_write_timeout(Some(CONTROL_TIMEOUT))?;
    serde_json::to_writer(&mut stream, request).map_err(io::Error::other)?;
    stream.write_all(b"\n")?;
    stream.flush()?;
    let response = read_message(stream.try_clone()?)?;
    serde_json::from_str(&response).map_err(|error| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid GUI response: {error}"),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn request_parsing_uses_newline_delimited_json_and_defaults_args() {
        let request = parse_request("{\"command\":\"status\"}\n").expect("valid request");
        assert_eq!(request.command, "status");
        assert_eq!(request.args, Value::Null);
        assert!(parse_request("").is_err());
        assert!(parse_request("{\"command\":\"\"}").is_err());
        assert!(parse_request("not json").is_err());
    }

    #[test]
    fn response_shape_is_ok_with_data_or_error() {
        let success = serde_json::to_value(ControlResponse::success(json!({"screen": "chat"})))
            .expect("serialize success");
        assert_eq!(success, json!({"ok": true, "data": {"screen": "chat"}}));
        let error = serde_json::to_value(ControlResponse::error("unknown action"))
            .expect("serialize error");
        assert_eq!(error, json!({"ok": false, "error": "unknown action"}));
    }

    #[test]
    fn messages_are_newline_delimited_and_size_limited() {
        let response = ControlResponse::success(json!({"value": 1}));
        let mut bytes = Vec::new();
        write_response(&mut bytes, &response).expect("write response");
        assert!(bytes.ends_with(b"\n"));
        let decoded: ControlResponse =
            serde_json::from_str(&read_message(bytes.as_slice()).expect("read response"))
                .expect("decode response");
        assert_eq!(decoded, response);
        let oversized = vec![b'x'; MAX_CONTROL_MESSAGE_BYTES + 2];
        assert_eq!(
            read_message(oversized.as_slice())
                .expect_err("oversized message")
                .kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn endpoint_round_trip_is_in_the_runtime_directory() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let paths = MeaisPaths::from_home(directory.path());
        let endpoint = ControlEndpoint {
            pid: 42,
            transport: "test".into(),
            address: "local".into(),
            token: None,
        };
        write_endpoint(&paths, &endpoint).expect("write endpoint");
        assert_eq!(read_endpoint(&paths).expect("read endpoint"), endpoint);
        assert_eq!(
            endpoint_path(&paths),
            paths.runtime().join(CONTROL_ENDPOINT_FILE)
        );
        remove_endpoint(&paths, 7);
        assert!(endpoint_path(&paths).exists());
        remove_endpoint(&paths, 42);
        assert!(!endpoint_path(&paths).exists());
    }
}
