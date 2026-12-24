use std::path::PathBuf;

use sha2::{Digest, Sha256};

use base64::Engine;

use super::*;

fn descriptor_json(kind: &str) -> String {
    format!(
        r#"{{
        "schema":"meais-model/1", "id":"test-model", "display_name":"Test", "task":"chat", "license":"MIT", "tier":{{"min_vram_gib":0,"recommended_vram_gib":0,"gpu_min_cc":0}},
        "mirrors":[{{"kind":"{kind}","ref":"magnet:?xt=urn:btih:0123456789abcdef0123456789abcdef01234567"}}],
        "files":[{{"path":"weights.gguf","size":6,"sha256":"{}","sources":[]}}]
    }}"#,
        hex::encode(Sha256::digest(b"secret"))
    )
}

#[test]
fn p2p_schema_is_backward_compatible() {
    let descriptor: SuiteModelDescriptor = serde_json::from_str(
        &include_str!("../../assets/suite-index/descriptors/qwen3-vl-4b-instruct/meais-model.json")
            .replace("\n", "\n"),
    )
    .unwrap();
    assert!(descriptor.magnet.is_none());
    for kind in ["p2p", "torrent", "magnet"] {
        let descriptor: SuiteModelDescriptor =
            serde_json::from_str(&descriptor_json(kind)).unwrap();
        descriptor.validate().unwrap();
        assert_eq!(descriptor.mirrors[0].kind.label(), "P2P");
        assert_eq!(descriptor.magnet_links().len(), 1);
        assert!(
            P2pFallbackSpec::from_signed_file(&descriptor, "weights.gguf")
                .unwrap()
                .is_some()
        );
    }
    assert!(serde_json::to_string(&descriptor_json("p2p"))
        .unwrap()
        .contains("p2p"));
}

#[test]
fn magnet_validation_accepts_v1_v2_and_hybrid() {
    for magnet in [
        "magnet:?xt=urn:btih:0123456789abcdef0123456789abcdef01234567",
        "magnet:?xt=urn:btih:0123456789ABCDEF0123456789ABCDEF01234567&dn=name",
        "magnet:?dn=name&xt=urn:btih:COCT2ID2TFNYKVSH76NVA5ERU6SFILLT",
        "magnet:?xt=urn:btmh:1220aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "magnet:?xt=urn:btmh:1220aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa&xt=urn:btih:0123456789abcdef0123456789abcdef01234567",
    ] {
        crate::mdl::types::validate_magnet_uri(magnet).unwrap();
    }
    for invalid in [
        "https://example.invalid/magnet",
        "magnet:?dn=no-hash",
        "magnet:?xt=urn:btih:short",
        "magnet:?xt=urn:btmh:short",
        "magnet:?xt=urn:btih:0123456789abcdef0123456789abcdef01234567..",
    ] {
        assert!(
            crate::mdl::types::validate_magnet_uri(invalid).is_err(),
            "{invalid}"
        );
    }
}

#[test]
fn fallback_needs_http_failure_valid_magnet_and_opt_in() {
    let magnet = "magnet:?xt=urn:btih:0123456789abcdef0123456789abcdef01234567";
    assert!(should_use_p2p_fallback(
        &P2pConfig::default(),
        Some(magnet),
        Some("HTTP 404")
    ));
    assert!(should_use_p2p_fallback(
        &P2pConfig::default(),
        Some(magnet),
        Some("connect timeout")
    ));
    assert!(!should_use_p2p_fallback(
        &P2pConfig::default(),
        Some(magnet),
        None
    ));
    assert!(!should_use_p2p_fallback(
        &P2pConfig {
            fallback_enabled: false,
            ..Default::default()
        },
        Some(magnet),
        Some("HTTP 404")
    ));
    assert!(!should_use_p2p_fallback(
        &P2pConfig::default(),
        Some("https://invalid"),
        Some("HTTP 404")
    ));
    assert!(!should_use_p2p_fallback(
        &P2pConfig::default(),
        None,
        Some("HTTP 404")
    ));
}

#[tokio::test]
async fn tampered_staged_file_never_replaces_a_model() {
    let directory = tempfile::tempdir().unwrap();
    let destination = directory.path().join("model.gguf");
    let staged = directory.path().join("staged").join("model.gguf");
    tokio::fs::create_dir(staged.parent().unwrap())
        .await
        .unwrap();
    tokio::fs::write(&destination, b"trusted").await.unwrap();
    tokio::fs::write(&staged, b"tampered").await.unwrap();
    let expected = hex::encode(Sha256::digest(b"signed"));
    let result = accept_verified_candidates(
        std::slice::from_ref(&staged),
        &destination,
        &expected,
        Some(6),
    )
    .await;
    assert!(matches!(result, Err(MeaisError::HashMismatch { .. })));
    assert_eq!(tokio::fs::read(&destination).await.unwrap(), b"trusted");
    assert!(staged.exists());

    tokio::fs::write(&staged, b"signed").await.unwrap();
    accept_verified_candidates(&[staged], &destination, &expected, Some(6))
        .await
        .unwrap();
    assert_eq!(tokio::fs::read(&destination).await.unwrap(), b"signed");
}

#[test]
fn unsafe_or_ambiguous_torrent_paths_are_rejected() {
    for component in ["..", ".", "a/b", "a\\b", ""] {
        assert!(path_from_components(&[component.into()]).is_err());
    }
    assert_eq!(
        path_from_components(&["suite".into(), "model.gguf".into()]).unwrap(),
        PathBuf::from("suite/model.gguf")
    );
    let files = vec![TorrentFile {
        name: "bundle/model.gguf".into(),
        size: 2,
    }];
    assert_eq!(
        select_torrent_files(&files, "model.gguf", Some(2)).unwrap(),
        vec![0]
    );
    assert!(select_torrent_files(&files, "model.gguf", Some(1)).is_err());
    let ambiguous = vec![
        TorrentFile {
            name: "one/model.gguf".into(),
            size: 2,
        },
        TorrentFile {
            name: "two/model.gguf".into(),
            size: 2,
        },
    ];
    assert!(select_torrent_files(&ambiguous, "model.gguf", Some(2)).is_err());
}

#[test]
fn seeding_is_off_and_hash_checked_before_network_access() {
    let seeder = P2pSeederManager::default();
    assert_eq!(seeder.status().state, SeederState::Disabled);
    seeder.pause_for_gpu_work();
    assert_eq!(seeder.status().state, SeederState::Disabled);
}

#[tokio::test]
async fn seeding_state_rate_and_gpu_transitions_need_no_network() {
    let seeder = P2pSeederManager::new(P2pConfig {
        seeding_enabled: true,
        pause_during_gpu_work: false,
        ..Default::default()
    });
    assert_eq!(seeder.status().state, SeederState::Idle);
    seeder.set_seeding_enabled(true).await.unwrap();
    seeder.set_gpu_busy(true);
    assert_eq!(
        seeder.status().state,
        SeederState::Idle,
        "disabled GPU pause does not claim seeding without verified models"
    );
    seeder
        .set_config(
            P2pConfig {
                seeding_enabled: true,
                ..Default::default()
            },
            vec![],
        )
        .await
        .unwrap();
    seeder.pause_for_gpu_work();
    assert_eq!(
        seeder.status().state,
        SeederState::Idle,
        "empty seeders remain idle while GPU work is active"
    );
    seeder.set_upload_limit(Some(512)).await.unwrap();
    assert_eq!(seeder.status().upload_limit_kib_s, Some(512));
    seeder.set_upload_limit(None).await.unwrap();
    let seeder = P2pSeederManager::new(P2pConfig {
        seeding_enabled: true,
        ..Default::default()
    });
    let metadata_counted_before_network = P2pSeedModel {
        magnet: "magnet:?xt=urn:btih:0123456789abcdef0123456789abcdef01234567".into(),
        path: PathBuf::from("no-network-access.gguf"),
        relative_file: "no-network-access.gguf".into(),
        expected_sha256: "ab".repeat(32),
        expected_size: 1,
    };
    *seeder.lock(&seeder.models) = vec![metadata_counted_before_network];
    seeder.update_requested_state();
    seeder.pause_for_gpu_work();
    assert_eq!(seeder.status().state, SeederState::PausedForGpu);
    seeder.resume_after_gpu_work();
    assert_eq!(seeder.status().state, SeederState::Seeding);
    assert_eq!(
        requested_state(
            &P2pConfig {
                seeding_enabled: true,
                ..Default::default()
            },
            false,
            1
        ),
        SeederState::Seeding
    );
    assert_eq!(
        requested_state(
            &P2pConfig {
                seeding_enabled: true,
                ..Default::default()
            },
            true,
            1
        ),
        SeederState::PausedForGpu
    );
    assert_eq!(
        requested_state(
            &P2pConfig {
                seeding_enabled: true,
                ..Default::default()
            },
            false,
            1
        ),
        SeederState::Seeding
    );
    assert_eq!(seeder.status().upload_limit_kib_s, Some(2048));
    seeder.set_upload_limit(None).await.unwrap();
    assert_eq!(seeder.status().upload_limit_kib_s, None);
    assert!(seeder.set_upload_limit(Some(0)).await.is_err());
    seeder.stop_seeding().await.unwrap();
    assert_eq!(seeder.status().state, SeederState::Disabled);
    assert_eq!(seeder.status().model_count, 0);
    seeder.set_seeding_enabled(true).await.unwrap();
    assert_eq!(seeder.status().state, SeederState::Idle);
    seeder.stop_seeding().await.unwrap();
    assert_eq!(seeder.status().state, SeederState::Disabled);
}

#[test]
fn signed_catalog_helper_rejects_a_modified_descriptor() {
    let json = descriptor_json("p2p");
    let index = format!(
        r#"{{"head":"test","serial":1,"generated_at":"now","models":[{{"id":"test-model","repo":"owner/model","revision":"main","sha256":"{}"}}]}}"#,
        hex::encode(Sha256::digest(json.as_bytes()))
    );
    let signing_key = ed25519_dalek::SigningKey::from_bytes(&[7; 32]);
    let public = signing_key.verifying_key();
    let public_pem = format!(
        "-----BEGIN PUBLIC KEY-----\n{}\n-----END PUBLIC KEY-----\n",
        base64::engine::general_purpose::STANDARD.encode(to_spki(public.as_bytes()))
    );
    use ed25519_dalek::Signer;
    let signature = base64::engine::general_purpose::STANDARD
        .encode(signing_key.sign(index.as_bytes()).to_bytes());
    let catalog = P2pFallbackDownloader::catalog_from_signed_parts(
        index.as_bytes(),
        &signature,
        &public_pem,
        &[("test-model", &json)],
    )
    .unwrap();
    assert_eq!(catalog.models[0].descriptor.magnet_links().len(), 1);
    assert!(P2pFallbackDownloader::catalog_from_signed_parts(
        index.as_bytes(),
        &signature,
        &public_pem,
        &[("test-model", &json.replace("test-model", "other-model"))]
    )
    .is_err());
}

fn to_spki(key: &[u8; 32]) -> [u8; 44] {
    let mut bytes = [0; 44];
    bytes[..12].copy_from_slice(&[
        0x30, 0x2a, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x03, 0x21, 0x00,
    ]);
    bytes[12..].copy_from_slice(key);
    bytes
}
