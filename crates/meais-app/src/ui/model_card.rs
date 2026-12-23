use egui::{Color32, Frame, Label, RichText, Sense, Stroke, Ui};
use meais_core::mdl::ModelFit;
use uuid::Uuid;

use crate::i18n::{message, t, Language};
use crate::jobs::DownloadViewState;
use crate::theme::{
    ELEVATED, ERROR, HONEY, RADIUS_SMALL, SPACE_1, SPACE_2, SUCCESS, TEXT_PRIMARY, TEXT_SECONDARY,
    WARNING,
};
use crate::ui::job_progress::progress_bar;
use crate::views::format_bytes;

pub struct ModelCardData<'a> {
    pub name: &'a str,
    pub id: &'a str,
    pub detail: &'a str,
    pub size_bytes: u64,
    pub fit: ModelFit,
    pub installed: bool,
    pub selected: bool,
    pub reduced_motion: bool,
    pub download: Option<&'a DownloadViewState>,
    pub downloadable: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelCardAction {
    Select,
    Download(String),
    CancelDownload(Uuid),
}

pub(crate) fn resolve_model_card_action(
    select_clicked: bool,
    action: Option<ModelCardAction>,
) -> Option<ModelCardAction> {
    match action {
        download @ Some(ModelCardAction::Download(_)) => download,
        cancel @ Some(ModelCardAction::CancelDownload(_)) => cancel,
        Some(ModelCardAction::Select) => Some(ModelCardAction::Select),
        None if select_clicked => Some(ModelCardAction::Select),
        None => None,
    }
}

pub fn model_card(
    ui: &mut Ui,
    language: Language,
    data: ModelCardData<'_>,
) -> Option<ModelCardAction> {
    let mut action = None;
    let output = Frame::new()
        .fill(ELEVATED)
        .stroke(Stroke::new(
            1.0,
            if data.selected {
                HONEY
            } else {
                crate::theme::BORDER
            },
        ))
        .corner_radius(RADIUS_SMALL)
        .inner_margin(SPACE_2)
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.add(Label::new(RichText::new(data.name).strong().color(TEXT_PRIMARY)).wrap());
                fit_badge(ui, language, data.fit);
            });
            if !data.id.is_empty() {
                ui.add(
                    Label::new(
                        RichText::new(data.id)
                            .monospace()
                            .small()
                            .color(TEXT_SECONDARY),
                    )
                    .wrap(),
                );
            }
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(format_bytes(data.size_bytes))
                        .small()
                        .color(TEXT_SECONDARY),
                );
                if !data.detail.is_empty() {
                    ui.label(RichText::new(data.detail).small().color(TEXT_SECONDARY));
                }
                let (state, color) = if data.installed {
                    (format!("✓ {}", t(language, "Installed")), SUCCESS)
                } else {
                    (
                        format!("○ {}", t(language, "Not installed")),
                        TEXT_SECONDARY,
                    )
                };
                ui.label(RichText::new(state).small().strong().color(color));
            });
            if data.downloadable
                && !data.installed
                && data.download.is_none()
                && ui.small_button(t(language, "Download")).clicked()
            {
                action = Some(ModelCardAction::Download(data.id.to_owned()));
            }
            if let Some(download) = data.download {
                ui.add_space(SPACE_1);
                let percent = download
                    .progress
                    .fraction
                    .map(|fraction| format!(" · {:.0}%", fraction * 100.0))
                    .unwrap_or_default();
                ui.label(
                    RichText::new(format!(
                        "↓ {}{percent}",
                        message(language, &download.progress.step)
                    ))
                    .small()
                    .color(HONEY),
                );
                progress_bar(ui, download.progress.fraction, data.reduced_motion);
                if download.progress.is_running()
                    && ui.small_button(t(language, "Cancel download")).clicked()
                {
                    action = Some(ModelCardAction::CancelDownload(download.job.id));
                }
            }
        });
    resolve_model_card_action(output.response.interact(Sense::click()).clicked(), action)
}

pub fn fit_badge(ui: &mut Ui, language: Language, fit: ModelFit) {
    let (color, icon): (Color32, &str) = match fit {
        ModelFit::Fits => (SUCCESS, "✓"),
        ModelFit::Tight => (WARNING, "!"),
        ModelFit::TooLarge => (ERROR, "×"),
    };
    Frame::new()
        .fill(color.gamma_multiply(0.12))
        .stroke(Stroke::new(1.0, color))
        .corner_radius(RADIUS_SMALL)
        .inner_margin(egui::Margin::symmetric(SPACE_1 as i8, 2))
        .show(ui, |ui| {
            ui.label(
                RichText::new(format!("{icon} {}", t(language, fit.label())))
                    .small()
                    .strong()
                    .color(color),
            );
        });
}

#[cfg(test)]
mod tests {
    use super::resolve_model_card_action;
    use crate::ui::ModelCardAction;

    #[test]
    fn model_row_actions_are_not_replaced_by_row_selection() {
        let download = Some(ModelCardAction::Download("av1-model".into()));
        assert_eq!(
            resolve_model_card_action(true, download).expect("download"),
            ModelCardAction::Download("av1-model".into())
        );
        let id = uuid::Uuid::new_v4();
        let cancel = Some(ModelCardAction::CancelDownload(id));
        assert_eq!(
            resolve_model_card_action(true, cancel).expect("cancel"),
            ModelCardAction::CancelDownload(id)
        );
        assert_eq!(
            resolve_model_card_action(true, None).expect("select"),
            ModelCardAction::Select
        );
        assert!(resolve_model_card_action(false, None).is_none());
    }
}
