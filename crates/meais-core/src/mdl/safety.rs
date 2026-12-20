use std::collections::BTreeSet;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, ToSocketAddrs};

use reqwest::Url;

use crate::{MeaisError, Result};

pub const DEFAULT_HOST_SUFFIXES: &[&str] = &[
    "huggingface.co",
    "hf.co",
    "kaggle.com",
    "modelscope.cn",
    "drive.google.com",
    "docs.google.com",
    "googleusercontent.com",
    "github.com",
    "githubusercontent.com",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetyPolicy {
    pub allow_http: bool,
    pub allow_private: bool,
    pub extra_hosts: BTreeSet<String>,
}

pub type UrlGuard = SafetyPolicy;

impl Default for SafetyPolicy {
    fn default() -> Self {
        Self {
            allow_http: false,
            allow_private: false,
            extra_hosts: BTreeSet::new(),
        }
    }
}

impl SafetyPolicy {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn loopback() -> Self {
        Self {
            allow_http: true,
            allow_private: true,
            extra_hosts: BTreeSet::from([
                "127.0.0.1".into(),
                "::1".into(),
                "localhost".into(),
            ]),
        }
    }

    pub fn with_extra_host(mut self, host: impl Into<String>) -> Self {
        self.extra_hosts
            .insert(host.into().trim_end_matches('.').to_ascii_lowercase());
        self
    }

    pub fn check(&self, url: &str) -> Result<Url> {
        let parsed = self.check_parts(url)?;
        let host = normalized_host(&parsed);
        if host.is_empty() {
            return Err(MeaisError::UnsafeUrl("the URL has no host".into()));
        }
        if host.parse::<IpAddr>().is_ok() || self.allow_private {
            return self.check_addresses(&parsed, &[]);
        }
        let port = parsed.port_or_known_default().unwrap_or(443);
        let addresses = (host.as_str(), port)
            .to_socket_addrs()
            .map_err(|_| MeaisError::UnsafeUrl(format!("could not resolve {host}")))?
            .map(|address| address.ip())
            .collect::<Vec<_>>();
        if addresses.is_empty() {
            return Err(MeaisError::UnsafeUrl(format!("could not resolve {host}")));
        }
        self.check_addresses(&parsed, &addresses)
    }

    pub fn check_with_resolver<F>(&self, url: &str, resolve: F) -> Result<Url>
    where
        F: FnOnce(&str) -> Vec<IpAddr>,
    {
        let parsed = self.check_parts(url)?;
        let host = normalized_host(&parsed);
        let addresses = if host.parse::<IpAddr>().is_ok() {
            Vec::new()
        } else {
            resolve(&host)
        };
        if host.parse::<IpAddr>().is_err() && addresses.is_empty() && !self.allow_private {
            return Err(MeaisError::UnsafeUrl(format!("could not resolve {host}")));
        }
        self.check_addresses(&parsed, &addresses)
    }

    pub fn check_addresses(&self, url: &Url, addresses: &[IpAddr]) -> Result<Url> {
        self.check_parts(url.as_str())?;
        if self.allow_private {
            return Ok(url.clone());
        }
        let https = url.scheme() == "https";
        for address in addresses {
            if is_blocked(*address) && !(https && is_fake_ip(*address)) {
                return Err(MeaisError::UnsafeUrl(format!(
                    "downloads must not use a private or non-public address for {}",
                    url.host_str().unwrap_or_default()
                )));
            }
        }
        if let Ok(address) = normalized_host(url).parse::<IpAddr>() {
            if is_blocked(address) && !(https && is_fake_ip(address)) {
                return Err(MeaisError::UnsafeUrl(format!(
                    "downloads must not use a private or non-public address for {address}"
                )));
            }
        }
        Ok(url.clone())
    }

    fn check_parts(&self, url: &str) -> Result<Url> {
        let parsed = Url::parse(url.trim())
            .map_err(|error| MeaisError::UnsafeUrl(error.to_string()))?;
        let scheme_allowed = parsed.scheme() == "https"
            || (self.allow_http && parsed.scheme() == "http");
        if !scheme_allowed || parsed.host_str().is_none() {
            return Err(MeaisError::UnsafeUrl(
                "downloads must use HTTPS on a populated host".into(),
            ));
        }
        if !parsed.username().is_empty() || parsed.password().is_some() {
            return Err(MeaisError::UnsafeUrl(
                "downloads must not include credentials".into(),
            ));
        }
        let host = normalized_host(&parsed);
        if !host_allowed(&host, &self.extra_hosts) {
            return Err(MeaisError::UnsafeUrl(format!(
                "downloads must come from an allowed host, not {host}"
            )));
        }
        Ok(parsed)
    }
}

pub fn validate_download_url(url: &str) -> Result<Url> {
    SafetyPolicy::default().check(url)
}

fn normalized_host(url: &Url) -> String {
    url.host_str()
        .unwrap_or_default()
        .trim_end_matches('.')
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase()
}

fn host_allowed(host: &str, extra_hosts: &BTreeSet<String>) -> bool {
    if extra_hosts.contains(host) {
        return true;
    }
    DEFAULT_HOST_SUFFIXES
        .iter()
        .any(|suffix| host == *suffix || host.ends_with(&format!(".{suffix}")))
}

fn is_fake_ip(address: IpAddr) -> bool {
    match address {
        IpAddr::V4(address) => {
            let octets = address.octets();
            octets[0] == 198 && (18..=19).contains(&octets[1])
        }
        IpAddr::V6(_) => false,
    }
}

fn is_blocked(address: IpAddr) -> bool {
    match address {
        IpAddr::V4(address) => blocked_ipv4(address),
        IpAddr::V6(address) => blocked_ipv6(address),
    }
}

fn blocked_ipv4(address: Ipv4Addr) -> bool {
    let octets = address.octets();
    octets[0] == 0
        || (octets[0] == 198 && (18..=19).contains(&octets[1]))
        || address.is_private()
        || address.is_loopback()
        || address.is_link_local()
        || octets[0] >= 240
        || (octets[0] == 192 && octets[1] == 0 && octets[2] == 0)
        || address.is_multicast()
        || address.is_unspecified()
        || address.is_broadcast()
        || address.is_documentation()
        || (octets[0] == 100 && (64..=127).contains(&octets[1]))
}

fn blocked_ipv6(address: Ipv6Addr) -> bool {
    let segments = address.segments();
    if address.is_loopback()
        || address.is_unspecified()
        || address.is_multicast()
        || address.is_unique_local()
        || address.is_unicast_link_local()
        || (segments[0] == 0x2001 && segments[1] == 0x0db8)
    {
        return true;
    }
    if let Some(mapped) = address.to_ipv4_mapped() {
        return blocked_ipv4(mapped);
    }
    if let Some(compatible) = address.to_ipv4() {
        return blocked_ipv4(compatible);
    }
    false
}

#[cfg(test)]
mod tests {
    use std::net::IpAddr;

    use super::SafetyPolicy;

    const URL: &str = "https://huggingface.co/org/model/resolve/main/model.bin";

    #[test]
    fn default_policy_requires_https_and_an_allowed_host() {
        let policy = SafetyPolicy::default();
        assert!(policy
            .check_with_resolver(URL, |_| vec!["8.8.8.8".parse().expect("IP")])
            .is_ok());
        assert!(policy.check("http://huggingface.co/model").is_err());
        assert!(policy
            .check_with_resolver("https://example.com/model", |_| vec![
                "8.8.8.8".parse().expect("IP")
            ])
            .is_err());
        assert!(policy
            .check("https://user:password@huggingface.co/model")
            .is_err());
        assert!(SafetyPolicy::default()
            .check_with_resolver("https://huggingface.co.evil.example/model", |_| vec![
                "8.8.8.8".parse().expect("IP")
            ])
            .is_err());
    }

    #[test]
    fn private_loopback_link_local_and_mapped_addresses_are_refused() {
        for address in [
            "10.1.2.3",
            "127.0.0.1",
            "169.254.1.1",
            "192.168.0.2",
            "0.0.0.0",
            "::1",
            "fe80::1",
            "::ffff:127.0.0.1",
        ] {
            let ip: IpAddr = address.parse().expect("IP address");
            assert!(SafetyPolicy::default()
                .check_with_resolver(URL, |_| vec![ip])
                .is_err(), "{address}");
        }
    }

    #[test]
    fn fake_ip_is_limited_to_allowlisted_https() {
        for address in ["198.18.0.7", "198.19.255.1"] {
            let ip: IpAddr = address.parse().expect("IP address");
            assert!(SafetyPolicy::default()
                .check_with_resolver(URL, |_| vec![ip])
                .is_ok());
        }
        let ip: IpAddr = "198.18.0.7".parse().expect("IP address");
        let policy = SafetyPolicy {
            allow_http: true,
            ..SafetyPolicy::default()
        };
        assert!(policy
            .check_with_resolver("http://huggingface.co/model", |_| vec![ip])
            .is_err());
    }

    #[test]
    fn loopback_policy_is_an_explicit_opt_in() {
        let policy = SafetyPolicy::loopback();
        assert!(policy.check("http://127.0.0.1:8080/model").is_ok());
        assert!(policy.check("http://[::1]:8080/model").is_ok());
        assert!(SafetyPolicy::default()
            .check("https://127.0.0.1/model")
            .is_err());
    }
}
