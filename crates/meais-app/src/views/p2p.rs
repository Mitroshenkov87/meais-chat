use eframe::egui::{self, RichText};
use meais_core::mdl::SeederState;

use crate::{
    i18n::{t, Language},
    state::AppState,
    theme::{show_card, HONEY, SPACE_2, SPACE_4, TEXT_PRIMARY, TEXT_SECONDARY},
};

pub const P2P_WARNING: &str = "Enabling P2P seeding may share downloaded models over P2P (BitTorrent). Your IP address is visible to other peers in BitTorrent swarms. P2P seeding is opt-in and fully user-controlled. Enabling P2P seeding is recommended for users with unlimited internet.";

pub fn warning(language: Language) -> &'static str {
    t(language, P2P_WARNING)
}

/// Identical warning and controls in Settings and Models keep this opt-in
/// explicit wherever downloaded models are managed.
pub fn show(ui: &mut egui::Ui, state: &mut AppState) {
    let language = state.settings.language;
    show_card(ui, |ui| {
        ui.vertical(|ui| {
            ui.label(
                RichText::new(t(language, "Pirate Face · P2P networking"))
                    .strong()
                    .color(TEXT_PRIMARY)
                    .size(17.0),
            );
            ui.add_space(SPACE_2);
            // A prominent, always-visible card accompanies explicit seeding controls.
            ui.colored_label(HONEY, RichText::new(warning(language)).strong());
            ui.add_space(SPACE_4);
            ui.checkbox(
                &mut state.settings.p2p.fallback_enabled,
                t(language, "Enable P2P fallback download (Pirate Face / BitTorrent) when Hugging Face is unreachable"),
            );
            ui.checkbox(
                &mut state.settings.p2p.seeding_enabled,
                t(language, "Enable P2P seeding of downloaded models while MEAIS Chat is open (off by default)"),
            );
            ui.add_space(SPACE_2);
            ui.horizontal(|ui| {
                ui.label(t(language, "Upload bandwidth limit (KiB/s)"));
                let mut unlimited = state.settings.p2p.upload_limit_kib_s.is_none();
                if ui.checkbox(&mut unlimited, t(language, "Unlimited")).changed() {
                    state.settings.p2p.upload_limit_kib_s = (!unlimited).then_some(2048);
                }
                if !unlimited {
                    let mut limit = state.settings.p2p.upload_limit_kib_s.unwrap_or(2048);
                    if ui.add(egui::DragValue::new(&mut limit).range(1..=1_048_576).suffix(" KiB/s")).changed() {
                        state.settings.p2p.upload_limit_kib_s = Some(limit);
                    }
                }
            });
            ui.checkbox(
                &mut state.settings.p2p.pause_during_gpu_work,
                t(language, "Automatically pause seeding during GPU generation or training"),
            );
            ui.add_space(SPACE_4);
            let status = state.p2p_status();
            let state_label = match status.state {
                SeederState::Disabled => t(language, "Seeding disabled"),
                SeederState::Idle => t(language, "Seeding idle: no verified models with signed magnets"),
                SeederState::Seeding => t(language, "Seeding"),
                SeederState::PausedForGpu => t(language, "Seeding paused for GPU work"),
            };
            ui.label(RichText::new(state_label).color(TEXT_PRIMARY).strong());
            let stats = [
                t(language, "Verified torrents").to_owned(),
                status.model_count.to_string(),
                t(language, "Peers").to_owned(),
                status.peers.to_string(),
                t(language, "Uploaded").to_owned(),
                status.uploaded_bytes.to_string(),
                t(language, "Upload speed").to_owned(),
                (status.upload_speed_bytes_per_sec / 1024).to_string(),
            ]
            .into_iter()
            .fold(
                t(language, "{}: {} | {}: {} | {}: {} | {}: {} KiB").to_owned(),
                |rendered, value| rendered.replacen("{}", &value, 1),
            );
            ui.label(RichText::new(stats).color(TEXT_SECONDARY));
            if let Some(error) = &status.last_error {
                ui.colored_label(crate::theme::ERROR, error);
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::P2pSettings;

    #[test]
    fn p2p_defaults_are_fail_closed() {
        let settings = P2pSettings::default();
        assert!(settings.fallback_enabled);
        assert!(!settings.seeding_enabled);
        assert!(settings.pause_during_gpu_work);
        assert_eq!(settings.upload_limit_kib_s, Some(2048));
        let legacy: P2pSettings = serde_json::from_value(serde_json::json!({})).unwrap();
        assert_eq!(legacy, settings);
    }

    #[test]
    fn warnings_disclose_peers_ip_opt_in_and_unlimited_internet() {
        let english = warning(Language::English);
        assert!(english.contains("IP address is visible"));
        assert!(english.contains("unlimited internet"));
        assert!(english.contains("opt-in and fully user-controlled"));
        assert!(english.contains("BitTorrent"));
        let russian = warning(Language::Russian);
        assert!(russian.contains("IP-адрес виден"));
        assert!(russian.contains("безлимитном интернете"));
        assert!(russian.contains("строго по желанию пользователя"));
        assert!(russian.contains("BitTorrent"));
    }
}
