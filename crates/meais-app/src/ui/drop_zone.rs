use std::path::{Path, PathBuf};

use egui::{Align2, FontId, Rect, Sense, Stroke, Ui, Vec2, WidgetInfo};

use crate::i18n::{t, Language};
use crate::icons::{paint_icon, OrbIcon};
use crate::theme::{BORDER, HONEY, HOVER_FILL, PANEL, RADIUS, SPACE_3, TEXT_SECONDARY};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DropTarget {
    Folder,
    MediaFile,
    ProjectFile,
    Document,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DropSelection {
    pub path: Option<PathBuf>,
    pub item_count: usize,
}

pub fn drop_zone(
    ui: &mut Ui,
    _id: &str,
    language: Language,
    title: &str,
    hint: &str,
    target: DropTarget,
) -> Option<DropSelection> {
    let width = ui.available_width();
    let (rect, response) = ui.allocate_exact_size(Vec2::new(width, 76.0), Sense::hover());
    let pointer_over = ui
        .ctx()
        .pointer_hover_pos()
        .is_some_and(|position| rect.contains(position));
    let hovering_files = pointer_over && ui.input(|input| !input.raw.hovered_files.is_empty());
    if ui.is_rect_visible(rect) {
        ui.painter().rect_filled(
            rect,
            RADIUS,
            if hovering_files { HOVER_FILL } else { PANEL },
        );
        dashed_rect(
            ui,
            rect,
            if hovering_files { HONEY } else { BORDER },
            if hovering_files { 2.0 } else { 1.0 },
        );
        paint_icon(
            ui.painter(),
            Rect::from_center_size(
                egui::pos2(rect.left() + SPACE_3 + 18.0, rect.center().y),
                Vec2::splat(36.0),
            ),
            OrbIcon::Folder,
            hovering_files,
        );
        ui.painter().text(
            egui::pos2(
                rect.left() + SPACE_3 * 2.0 + 36.0,
                rect.top() + SPACE_3 + 10.0,
            ),
            Align2::LEFT_CENTER,
            if hovering_files {
                t(language, "Release to use these files")
            } else {
                title
            },
            FontId::proportional(14.0),
            if hovering_files {
                HONEY
            } else {
                crate::theme::TEXT_PRIMARY
            },
        );
        ui.painter().text(
            egui::pos2(
                rect.left() + SPACE_3 * 2.0 + 36.0,
                rect.top() + SPACE_3 + 32.0,
            ),
            Align2::LEFT_CENTER,
            hint,
            FontId::proportional(12.0),
            TEXT_SECONDARY,
        );
    }
    response.widget_info(|| {
        WidgetInfo::labeled(egui::accesskit::Role::Unknown, ui.is_enabled(), title)
    });
    if !pointer_over {
        return None;
    }
    let paths = ui.input(|input| {
        input
            .raw
            .dropped_files
            .iter()
            .map(|file| file.path().to_path_buf())
            .collect::<Vec<_>>()
    });
    if paths.is_empty() {
        return None;
    }
    let path = select_dropped_path(&paths, target);
    Some(DropSelection {
        path,
        item_count: paths.len(),
    })
}

pub fn select_dropped_path(paths: &[PathBuf], target: DropTarget) -> Option<PathBuf> {
    match target {
        DropTarget::Folder => paths.iter().find_map(|path| {
            if path.is_dir() {
                Some(path.clone())
            } else if path.is_file() {
                path.parent().map(Path::to_path_buf)
            } else {
                None
            }
        }),
        DropTarget::MediaFile => paths
            .iter()
            .find(|path| path.is_file() && is_media_file(path))
            .cloned(),
        DropTarget::ProjectFile => paths
            .iter()
            .find(|path| {
                path.is_file()
                    && path
                        .extension()
                        .and_then(|extension| extension.to_str())
                        .is_some_and(|extension| extension.eq_ignore_ascii_case("json"))
            })
            .cloned(),
        DropTarget::Document => paths
            .iter()
            .find(|path| {
                path.is_file()
                    && path
                        .extension()
                        .and_then(|extension| extension.to_str())
                        .is_some_and(|extension| {
                            ["txt", "fb2", "epub", "docx"]
                                .iter()
                                .any(|candidate| extension.eq_ignore_ascii_case(candidate))
                        })
            })
            .cloned(),
    }
}

fn is_media_file(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            matches!(
                extension.to_ascii_lowercase().as_str(),
                "avi"
                    | "m4a"
                    | "m4v"
                    | "mkv"
                    | "mov"
                    | "mp3"
                    | "mp4"
                    | "mpeg"
                    | "mpg"
                    | "ogg"
                    | "opus"
                    | "wav"
                    | "webm"
                    | "wmv"
            )
        })
}

fn dashed_rect(ui: &Ui, rect: Rect, color: egui::Color32, width: f32) {
    let stroke = Stroke::new(width, color);
    let dash = 7.0;
    let gap = 5.0;
    for y in [rect.top(), rect.bottom()] {
        let mut x = rect.left();
        while x < rect.right() {
            ui.painter().line_segment(
                [
                    egui::pos2(x, y),
                    egui::pos2((x + dash).min(rect.right()), y),
                ],
                stroke,
            );
            x += dash + gap;
        }
    }
    for x in [rect.left(), rect.right()] {
        let mut y = rect.top();
        while y < rect.bottom() {
            ui.painter().line_segment(
                [
                    egui::pos2(x, y),
                    egui::pos2(x, (y + dash).min(rect.bottom())),
                ],
                stroke,
            );
            y += dash + gap;
        }
    }
}

pub fn drop_notice(language: Language, selection: &DropSelection, subject: &str) -> String {
    match language {
        Language::English => {
            let count = format!(
                "{} item{} dropped",
                selection.item_count,
                if selection.item_count == 1 { "" } else { "s" }
            );
            match &selection.path {
                Some(path) => format!("{count} · {subject}: {}", path.display()),
                None => format!("{count} · no suitable {subject} found"),
            }
        }
        Language::Russian => {
            let count = format!("Перетащено элементов: {}", selection.item_count);
            match &selection.path {
                Some(path) => format!("{count} · {subject}: {}", path.display()),
                None => format!("{count} · подходящий элемент не найден: {subject}"),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    static NEXT_TEST_DIRECTORY_ID: AtomicU64 = AtomicU64::new(0);

    struct TestDirectory(PathBuf);

    impl TestDirectory {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "meais-drop-{name}-{}-{}",
                std::process::id(),
                NEXT_TEST_DIRECTORY_ID.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&path).expect("test directory");
            Self(path)
        }
    }

    impl Drop for TestDirectory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn folder_drop_accepts_a_directory_or_a_files_parent() {
        let directory = TestDirectory::new("folder");
        let nested = directory.0.join("nested");
        std::fs::create_dir(&nested).expect("nested directory");
        let image = nested.join("image.png");
        std::fs::write(&image, []).expect("image placeholder");
        assert_eq!(
            select_dropped_path(std::slice::from_ref(&image), DropTarget::Folder),
            Some(nested.clone())
        );
        assert_eq!(
            select_dropped_path(&[image, nested.clone()], DropTarget::Folder),
            Some(nested)
        );
    }

    #[test]
    fn media_drop_skips_unsuitable_files() {
        let directory = TestDirectory::new("media");
        let notes = directory.0.join("notes.txt");
        let video = directory.0.join("input.MKV");
        std::fs::write(&notes, []).expect("notes");
        std::fs::write(&video, []).expect("video");
        assert_eq!(
            select_dropped_path(&[notes, video.clone()], DropTarget::MediaFile),
            Some(video)
        );
    }

    #[test]
    fn project_drop_only_accepts_json_files() {
        let directory = TestDirectory::new("project");
        let media = directory.0.join("input.mkv");
        let project = directory.0.join("checkpoint.JSON");
        std::fs::write(&media, []).expect("media");
        std::fs::write(&project, []).expect("project");
        assert_eq!(
            select_dropped_path(&[media, project.clone()], DropTarget::ProjectFile),
            Some(project)
        );
    }

    #[test]
    fn document_drop_accepts_book_files() {
        let directory = TestDirectory::new("document");
        let media = directory.0.join("input.mkv");
        let book = directory.0.join("novel.EPUB");
        std::fs::write(&media, []).expect("media");
        std::fs::write(&book, []).expect("book");
        assert_eq!(
            select_dropped_path(&[media, book.clone()], DropTarget::Document),
            Some(book)
        );
    }
}
