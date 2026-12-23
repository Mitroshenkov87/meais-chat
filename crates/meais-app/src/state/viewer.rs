use meais_viewer::browser::FolderEntry;
use meais_viewer::browser::FolderIndex;
use meais_viewer::browser::FolderScanOptions;
use meais_viewer::browser::SortDirection;
use meais_viewer::browser::SortOrder;
use meais_viewer::formats::MediaFormat;
use meais_viewer::inspect_metadata;
use meais_viewer::metadata::Histogram;
use meais_viewer::metadata::ImageMetadata;
use meais_viewer::metadata::ProvenanceBadge;
use meais_viewer::read_provenance_badge;
use meais_viewer::BatchConvertConfig;
use meais_viewer::BatchConvertPlan;
use meais_viewer::BatchConverter;
use meais_viewer::ClarityMediaKind;
use meais_viewer::ClarityRequest;
use meais_viewer::EnlargeOutputFormat;
use meais_viewer::EnlargeRequest;
use meais_viewer::EnlargeScale;
use meais_viewer::ViewportState;
use std::path::Path;
use std::path::PathBuf;

use super::{BackgroundTask, TaskPoll};

struct ViewerInspection {
    metadata: Result<ImageMetadata, String>,
    histogram: Option<Histogram>,
    provenance: Result<ProvenanceBadge, String>,
}

pub struct ViewerViewState {
    pub folder_path: String,
    pub scan_options: FolderScanOptions,
    pub index: Option<FolderIndex>,
    pub filter_text: String,
    pub viewport: ViewportState,
    pub metadata: Option<ImageMetadata>,
    pub provenance: Option<ProvenanceBadge>,
    pub histogram: Option<Histogram>,
    pub worker_model_id: String,
    pub enlarge_output: String,
    pub enlarge_scale: EnlargeScale,
    pub enlarge_format: EnlargeOutputFormat,
    pub enlarge_tiles: u32,
    pub face_enhance: bool,
    pub clarity_output: String,
    pub clarity: ClarityRequest,
    pub batch: BatchConvertConfig,
    pub batch_plan: Option<BatchConvertPlan>,
    pub inspector_open: bool,
    pub notice: Option<String>,
    pub scanning: bool,
    pub inspecting: bool,
    scan_task: Option<BackgroundTask<Result<FolderIndex, String>>>,
    inspect_task: Option<BackgroundTask<ViewerInspection>>,
    pending_open: Option<PathBuf>,
}

impl Default for ViewerViewState {
    fn default() -> Self {
        Self {
            folder_path: String::new(),
            scan_options: FolderScanOptions {
                read_dimensions: true,
                ..FolderScanOptions::default()
            },
            index: None,
            filter_text: String::new(),
            viewport: ViewportState::default(),
            metadata: None,
            provenance: None,
            histogram: None,
            worker_model_id: "viewcraft-upscaler".into(),
            enlarge_output: "enlarged.webp".into(),
            enlarge_scale: EnlargeScale::X4,
            enlarge_format: EnlargeOutputFormat::Webp,
            enlarge_tiles: 256,
            face_enhance: false,
            clarity_output: "restored.webp".into(),
            clarity: ClarityRequest::new(
                "viewcraft-upscaler",
                "input.webp",
                "restored.webp",
                ClarityMediaKind::Image,
            ),
            batch: BatchConvertConfig::default(),
            batch_plan: None,
            inspector_open: true,
            notice: None,
            scanning: false,
            inspecting: false,
            scan_task: None,
            inspect_task: None,
            pending_open: None,
        }
    }
}

impl ViewerViewState {
    pub fn open_folder(&mut self, path: PathBuf) {
        self.folder_path = path.to_string_lossy().into_owned();
        self.pending_open = None;
        self.scan();
    }

    pub fn scan(&mut self) {
        self.pending_open = None;
        let root = self.folder_path.trim().to_owned();
        let options = self.scan_options;
        self.scanning = true;
        self.notice = None;
        self.scan_task = Some(BackgroundTask::spawn(move || {
            FolderIndex::scan_with_options(&root, options).map_err(|error| error.to_string())
        }));
    }

    pub fn apply_filter(&mut self) {
        let Some(index) = &mut self.index else {
            return;
        };
        let mut filter = index.filter.clone();
        filter.text = self.filter_text.clone();
        if let Err(error) = index.set_filter(filter) {
            self.notice = Some(error.to_string());
        }
    }

    pub fn sort(&mut self, order: SortOrder, direction: SortDirection) {
        if let Some(index) = &mut self.index {
            if let Err(error) = index.set_sort(order, direction) {
                self.notice = Some(error.to_string());
            }
        }
    }

    pub fn select(&mut self, visible_index: usize) {
        if self
            .index
            .as_mut()
            .and_then(|index| index.select(visible_index))
            .is_some()
        {
            self.inspect_selected();
        }
    }

    pub fn selected_path(&self) -> Option<PathBuf> {
        self.index
            .as_ref()?
            .selected()
            .map(|entry| entry.path.clone())
    }

    pub fn open_asset(&mut self, path: &Path) {
        match FolderEntry::from_path(path.to_path_buf(), false) {
            Ok(entry) => {
                let mut index = FolderIndex::from_entries(path.to_path_buf(), vec![entry]);
                let _ = index.select_path(path);
                self.index = Some(index);
            }
            Err(error) => {
                self.notice = Some(error.to_string());
                return;
            }
        }
        if let Some(parent) = path.parent() {
            self.folder_path = parent.to_string_lossy().into_owned();
            self.scan();
            self.pending_open = Some(path.to_path_buf());
        } else {
            self.inspect_selected();
        }
    }

    pub fn inspect_selected(&mut self) {
        let Some(path) = self.selected_path() else {
            self.metadata = None;
            self.provenance = None;
            self.histogram = None;
            self.inspect_task = None;
            self.inspecting = false;
            return;
        };
        self.clarity.input_path = path.clone();
        self.enlarge_output = path
            .with_file_name(format!(
                "{}-enlarged.{}",
                path.file_stem()
                    .and_then(|name| name.to_str())
                    .unwrap_or("image"),
                self.enlarge_format.extension()
            ))
            .to_string_lossy()
            .into_owned();
        self.clarity_output = path
            .with_file_name(format!(
                "{}-clarity.{}",
                path.file_stem()
                    .and_then(|name| name.to_str())
                    .unwrap_or("image"),
                self.batch.encoder.format.canonical_extension()
            ))
            .to_string_lossy()
            .into_owned();
        self.metadata = None;
        self.provenance = None;
        self.histogram = None;
        self.inspecting = true;
        self.inspect_task = Some(BackgroundTask::spawn(move || {
            let metadata = inspect_metadata(&path).map_err(|error| error.to_string());
            let histogram = image::open(&path)
                .ok()
                .map(|image| Histogram::from_rgba_image(&image.into_rgba8()));
            let provenance = read_provenance_badge(&path).map_err(|error| error.to_string());
            ViewerInspection {
                metadata,
                histogram,
                provenance,
            }
        }));
    }

    pub fn poll_background(&mut self) -> bool {
        let scan_outcome = self.scan_task.as_ref().map(|task| task.poll());
        match scan_outcome {
            Some(TaskPoll::Ready(Ok(index))) => {
                self.scan_task = None;
                self.scanning = false;
                self.apply_scanned_index(index);
            }
            Some(TaskPoll::Ready(Err(error))) => {
                self.scan_task = None;
                self.scanning = false;
                self.notice = Some(error);
            }
            Some(TaskPoll::Disconnected) => {
                self.scan_task = None;
                self.scanning = false;
                self.notice = Some("The viewer folder scan worker disconnected".into());
            }
            Some(TaskPoll::Pending) | None => {}
        }

        let inspect_outcome = self.inspect_task.as_ref().map(|task| task.poll());
        match inspect_outcome {
            Some(TaskPoll::Ready(inspection)) => {
                self.inspect_task = None;
                self.inspecting = false;
                match inspection.metadata {
                    Ok(metadata) => {
                        self.metadata = Some(metadata);
                        self.histogram = inspection.histogram;
                    }
                    Err(error) => self.notice = Some(error),
                }
                match inspection.provenance {
                    Ok(badge) => self.provenance = Some(badge),
                    Err(error) => self.notice = Some(error),
                }
            }
            Some(TaskPoll::Disconnected) => {
                self.inspect_task = None;
                self.inspecting = false;
                self.notice = Some("The viewer inspector worker disconnected".into());
            }
            Some(TaskPoll::Pending) | None => {}
        }

        self.scan_task.is_some() || self.inspect_task.is_some()
    }

    fn apply_scanned_index(&mut self, mut index: FolderIndex) {
        if let Some(target) = self.pending_open.take() {
            if index.select_path(&target).is_none() {
                match FolderEntry::from_path(target.clone(), false) {
                    Ok(entry) => {
                        index = FolderIndex::from_entries(target, vec![entry]);
                        let _ = index.first();
                    }
                    Err(error) => self.notice = Some(error.to_string()),
                }
            }
        } else {
            let _ = index.first();
        }
        self.notice = Some(format!("Indexed {} files", index.visible_len()));
        self.index = Some(index);
        self.inspect_selected();
    }

    pub fn enlarge_request(&self) -> Result<EnlargeRequest, String> {
        let request = EnlargeRequest {
            model_id: self.worker_model_id.clone(),
            input_path: self
                .selected_path()
                .ok_or_else(|| "Select an image first".to_owned())?,
            output_path: self.enlarge_output.clone().into(),
            scale: self.enlarge_scale,
            tile_size: self.enlarge_tiles,
            face_enhance: self.face_enhance,
            output_format: self.enlarge_format,
        };
        request.validate().map_err(|error| error.to_string())?;
        Ok(request)
    }

    pub fn clarity_request(&self) -> Result<ClarityRequest, String> {
        let mut request = self.clarity.clone();
        request.model_id = self.worker_model_id.clone();
        request.input_path = self
            .selected_path()
            .ok_or_else(|| "Select an image first".to_owned())?;
        request.output_path = self.clarity_output.clone().into();
        request.media_kind = if self
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.format)
            .is_some_and(MediaFormat::is_video)
        {
            ClarityMediaKind::Video
        } else {
            ClarityMediaKind::Image
        };
        request.validate().map_err(|error| error.to_string())?;
        Ok(request)
    }

    pub fn start_enlarge(&mut self, jobs: &mut crate::jobs::JobsState) {
        match self
            .enlarge_request()
            .map(crate::jobs::ViewerJobRequest::Enlarge)
            .and_then(|request| jobs.start_viewer(request))
        {
            Ok(_) => {
                self.notice = Some(format!("Enlarge queued · {}", self.enlarge_output));
            }
            Err(error) => self.notice = Some(error),
        }
    }

    pub fn start_clarity(&mut self, jobs: &mut crate::jobs::JobsState) {
        match self
            .clarity_request()
            .map(crate::jobs::ViewerJobRequest::Clarity)
            .and_then(|request| jobs.start_viewer(request))
        {
            Ok(_) => {
                self.notice = Some(format!("Clarity queued · {}", self.clarity_output));
            }
            Err(error) => self.notice = Some(error),
        }
    }

    pub fn batch_plan(&self) -> Result<BatchConvertPlan, String> {
        if self.batch.dry_run {
            return Err("Disable dry run to write converted output files".into());
        }
        let inputs = self
            .index
            .as_ref()
            .map(|index| {
                index
                    .entries()
                    .iter()
                    .map(|entry| entry.path.clone())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        if inputs.is_empty() {
            return Err("Open a folder with convertible images first".into());
        }
        let converter =
            BatchConverter::new(self.batch.clone()).map_err(|error| error.to_string())?;
        converter.plan(&inputs).map_err(|error| error.to_string())
    }

    pub fn start_batch(&mut self, jobs: &mut crate::jobs::JobsState) {
        match self
            .batch_plan()
            .and_then(|plan| jobs.start_viewer(crate::jobs::ViewerJobRequest::Batch(plan)))
        {
            Ok(_) => {
                self.batch_plan = None;
                self.notice = Some(format!(
                    "Batch conversion queued · {}",
                    self.batch.output_directory.display()
                ));
            }
            Err(error) => self.notice = Some(error),
        }
    }
}
