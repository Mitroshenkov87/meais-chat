use std::{collections::HashMap, sync::LazyLock};

use serde::{Deserialize, Serialize};

static TRANSLATION_LOOKUP: LazyLock<HashMap<&'static str, &'static str>> =
    LazyLock::new(|| TRANSLATIONS.iter().copied().collect());

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Language {
    English,
    Russian,
}

impl Language {
    pub fn from_locale(locale: Option<&str>) -> Self {
        match locale {
            Some(locale) if locale.trim().to_ascii_lowercase().starts_with("ru") => Self::Russian,
            _ => Self::English,
        }
    }

    pub fn detect() -> Self {
        Self::from_locale(sys_locale::get_locale().as_deref())
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::English => "en",
            Self::Russian => "ru",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "en" => Ok(Self::English),
            "ru" => Ok(Self::Russian),
            _ => Err(format!("Expected language `en` or `ru`, got `{value}`")),
        }
    }

    pub fn toggled(self) -> Self {
        match self {
            Self::English => Self::Russian,
            Self::Russian => Self::English,
        }
    }
}

impl Default for Language {
    fn default() -> Self {
        Self::detect()
    }
}

pub fn t(language: Language, english: &'static str) -> &'static str {
    match language {
        Language::English => english,
        Language::Russian => TRANSLATION_LOOKUP.get(english).copied().unwrap_or(english),
    }
}

pub fn message(language: Language, english: &str) -> String {
    if language == Language::English {
        return english.to_owned();
    }
    if let Some(russian) = TRANSLATION_LOOKUP.get(english) {
        return (*russian).to_owned();
    }
    dynamic_message(english).unwrap_or_else(|| english.to_owned())
}

fn dynamic_message(english: &str) -> Option<String> {
    if let Some(error) = english.strip_prefix("Session restore failed: ") {
        return Some(format!("Не удалось восстановить сессию: {error}"));
    }
    if let Some(error) = english.strip_prefix("Final autosave failed: ") {
        return Some(format!("Ошибка финального автосохранения: {error}"));
    }
    if let Some(error) = english.strip_prefix("Model load failed: ") {
        return Some(format!("Не удалось загрузить модель: {error}"));
    }
    if let Some(error) = english.strip_prefix("Model unload failed: ") {
        return Some(format!("Ошибка выгрузки модели: {error}"));
    }
    if let Some(error) = english.strip_prefix("Invalid seed: ") {
        return Some(format!("Некорректное начальное число: {error}"));
    }
    if let Some(error) = english.strip_prefix("Signature verification failed: ") {
        return Some(format!("Ошибка проверки подписи: {error}"));
    }
    if let Some(error) = english.strip_prefix("Unable to save job history: ") {
        return Some(format!("Не удалось сохранить журнал задач: {error}"));
    }
    if let Some(error) = english.strip_prefix("Checksum mismatch: ") {
        return Some(format!("Контрольная сумма не совпадает: {error}"));
    }
    if let Some(error) = english.strip_prefix("Verification failed: ") {
        return Some(format!("Ошибка проверки: {error}"));
    }
    if let Some((name, path)) = english.split_once(" trained LoRA exported to ") {
        return Some(format!("Обученная LoRA {name} экспортирована в {path}"));
    }
    if let Some(name) = english.strip_suffix(" trained LoRA removed from library") {
        return Some(format!("Обученная LoRA {name} удалена из библиотеки"));
    }
    if let Some(error) = english.strip_prefix("Export failed: ") {
        return Some(format!("Ошибка экспорта: {error}"));
    }
    if let Some(error) = english.strip_prefix("Delete failed: ") {
        return Some(format!("Ошибка удаления: {error}"));
    }
    if let Some(error) = english.strip_prefix("Library scan failed: ") {
        return Some(format!("Ошибка сканирования библиотеки: {error}"));
    }
    if english == "Refusing to delete a LoRA outside its managed library" {
        return Some("Удаление LoRA вне управляемой библиотеки запрещено".to_owned());
    }
    if english == "This trained LoRA is no longer in the library" {
        return Some("Этой обученной LoRA больше нет в библиотеке".to_owned());
    }
    if let Some(error) = english.strip_prefix("Session restore failed: ") {
        return Some(format!("Не удалось восстановить сессию: {error}"));
    }
    if let Some(error) = english.strip_prefix("Final autosave failed: ") {
        return Some(format!("Ошибка финального автосохранения: {error}"));
    }
    if let Some(error) = english.strip_prefix("Model load failed: ") {
        return Some(format!("Не удалось загрузить модель: {error}"));
    }
    if let Some(error) = english.strip_prefix("Model unload failed: ") {
        return Some(format!("Не удалось выгрузить модель: {error}"));
    }
    if let Some(error) = english.strip_prefix("Invalid seed: ") {
        return Some(format!("Некорректное начальное число: {error}"));
    }
    if let Some(error) = english.strip_prefix("Signature verification failed: ") {
        return Some(format!("Ошибка проверки подписи: {error}"));
    }
    if let Some(error) = english.strip_prefix("Unable to save job history: ") {
        return Some(format!("Не удалось сохранить журнал задач: {error}"));
    }
    if let Some(error) = english.strip_prefix("Checksum mismatch: ") {
        return Some(format!("Контрольная сумма не совпадает: {error}"));
    }
    if let Some(error) = english.strip_prefix("Verification failed: ") {
        return Some(format!("Ошибка проверки: {error}"));
    }
    if let Some(error) = english.strip_prefix("Manifest valid · ") {
        return Some(format!("Манифест корректен · {error}"));
    }
    if let Some(rest) = english.strip_prefix("Recovered ") {
        if let Some((path, error)) = rest.split_once(" from its backup after: ") {
            return Some(format!(
                "{path} восстановлен из резервной копии после ошибки: {error}"
            ));
        }
    }
    if let Some(rest) = english.strip_prefix("Received ") {
        if let Some(target) = rest.strip_suffix(" handoff") {
            return Some(format!("Получены данные из {target}"));
        }
    }
    if let Some(count) = english.strip_suffix(" handoffs") {
        return Some(format!("Передач между экранами: {count}"));
    }
    if let Some(count) = english
        .strip_prefix("Queued ")
        .and_then(|rest| rest.strip_suffix(" narration segments"))
    {
        return Some(format!("Сегментов озвучания в очереди: {count}"));
    }
    if let Some(minutes) = english
        .strip_prefix("Assembly plan preview only (no audiobook file written): ")
        .and_then(|rest| rest.strip_suffix(" minutes"))
    {
        return Some(format!(
            "Только предпросмотр плана сборки (файл аудиокниги не создан): {minutes} мин."
        ));
    }
    if let Some(path) = english.strip_prefix("Project archive exported: ") {
        return Some(format!("Архив проекта экспортирован: {path}"));
    }
    if let Some(error) = english.strip_prefix("Project export failed: ") {
        return Some(format!(
            "Не удалось экспортировать проект: {}",
            message(Language::Russian, error)
        ));
    }
    if let Some(count) = english
        .strip_prefix("Preparing ")
        .and_then(|rest| rest.strip_suffix(" output file(s)"))
    {
        return Some(format!("Подготовка файлов результатов: {count}"));
    }
    if let Some(name) = english.strip_prefix("Unsafe archive member name `") {
        if let Some((name, _)) = name.split_once('`') {
            return Some(format!(
                "Небезопасное имя файла в архиве `{name}`; используйте относительный путь, совместимый с Windows, без `..`"
            ));
        }
    }
    if let Some(name) = english.strip_prefix("Duplicate archive member name `") {
        if let Some((name, _)) = name.split_once('`') {
            return Some(format!(
                "Имя файла в архиве `{name}` повторяется для разных результатов"
            ));
        }
    }
    if let Some(error) = english.strip_prefix("Invalid project export output path: ") {
        return Some(format!("Некорректный путь архива проекта: {error}"));
    }
    if let Some(error) = english.strip_prefix("I/O error while ") {
        return Some(format!("Ошибка ввода-вывода: {error}"));
    }
    if let Some(error) = english.strip_prefix("ZIP archive error: ") {
        return Some(format!("Ошибка ZIP-архива: {error}"));
    }
    if let Some(error) = english.strip_prefix("Unable to serialize project export metadata: ") {
        return Some(format!(
            "Не удалось сериализовать метаданные экспорта проекта: {error}"
        ));
    }
    if let Some(path) = english.strip_prefix("Exported ") {
        return Some(format!("Экспортировано: {path}"));
    }
    if let Some(job_id) = english
        .strip_prefix("Canvas plan preview only (job ")
        .and_then(|rest| rest.strip_suffix(" valid, no image generated)"))
    {
        return Some(format!(
            "Только предпросмотр плана Canvas (задание {job_id} корректно, изображение не создано)"
        ));
    }
    if let Some(path) = english.strip_prefix("Canvas source set to ") {
        return Some(format!("Источник Canvas: {path}"));
    }
    if let Some(path) = english.strip_prefix("Added ") {
        return Some(format!("Добавлено: {path}"));
    }
    if let Some(count) = english
        .strip_prefix("Scanned ")
        .and_then(|rest| rest.strip_suffix(" dataset images"))
    {
        return Some(format!("Изображений набора данных проверено: {count}"));
    }
    if let Some(count) = english
        .strip_prefix("Scanned ")
        .and_then(|rest| rest.strip_suffix(" voice clips"))
    {
        return Some(format!("Голосовых фрагментов проверено: {count}"));
    }
    if let Some(rest) = english.strip_prefix("Dry run ready: ") {
        return Some(format!("Проверка готова: {rest}"));
    }
    if let Some(path) = english.strip_prefix("Saved dry-run manifest to ") {
        return Some(format!("Манифест проверки сохранён: {path}"));
    }
    if let Some(name) = english
        .strip_prefix("Registered ")
        .and_then(|rest| rest.strip_suffix(" for Books narration"))
    {
        return Some(format!("Голос {name} зарегистрирован для озвучания книг"));
    }
    if let Some(count) = english
        .strip_prefix("Created ")
        .and_then(|rest| rest.strip_suffix(" pipeline stages"))
    {
        return Some(format!("Создано этапов обработки: {count}"));
    }
    if let Some(count) = english
        .strip_prefix("Indexed ")
        .and_then(|rest| rest.strip_suffix(" files"))
    {
        return Some(format!("Файлов проиндексировано: {count}"));
    }
    if let Some(rest) = english.strip_prefix("Batch plan preview only (no output files written): ")
    {
        if let Some((planned, skipped)) = rest
            .split_once(" planned, ")
            .and_then(|(left, right)| right.strip_suffix(" skipped").map(|right| (left, right)))
        {
            return Some(format!(
                "Только предпросмотр плана пакетной конвертации (выходные файлы не созданы): запланировано {planned}, пропущено {skipped}"
            ));
        }
    }
    if let Some(rest) = english.strip_prefix("Verified catalog serial ") {
        if let Some((serial, count)) = rest
            .split_once(" with ")
            .and_then(|(left, right)| right.strip_suffix(" entries").map(|right| (left, right)))
        {
            return Some(format!("Каталог проверен: серия {serial}, записей {count}"));
        }
    }
    if let Some(rest) = english.strip_prefix("Retried ") {
        if let Some((old, new)) = rest.split_once(" as job ") {
            return Some(format!("Задача {old} перезапущена как {new}"));
        }
    }
    if let Some(rest) = english.strip_prefix("Downloaded and verified ") {
        return Some(format!("Загружено и проверено: {rest}"));
    }
    if let Some(rest) = english.strip_prefix("Restricted datasets need at least 20 images; found ")
    {
        return Some(format!(
            "Для ограниченного набора нужно не менее 20 изображений; найдено {rest}"
        ));
    }
    if let Some(count) = english.strip_suffix(" images scanned") {
        return Some(format!("Проверено изображений: {count}"));
    }
    if let Some(count) = english.strip_suffix(" entries have technical issues") {
        return Some(format!("Записей с техническими проблемами: {count}"));
    }
    if let Some(rest) = english.strip_prefix("invalid model age: ") {
        return Some(format!(
            "Некорректный возраст модели: {}",
            message(Language::Russian, rest)
        ));
    }
    if let Some(rest) = english.strip_prefix("invalid training dataset: ") {
        return Some(format!(
            "Некорректный набор данных: {}",
            message(Language::Russian, rest)
        ));
    }
    if let Some(rest) = english.strip_prefix("invalid training configuration: ") {
        return Some(format!(
            "Некорректная конфигурация обучения: {}",
            message(Language::Russian, rest)
        ));
    }
    if let Some(rest) = english.strip_prefix("invalid training output: ") {
        return Some(format!(
            "Некорректный путь результатов: {}",
            message(Language::Russian, rest)
        ));
    }
    if let Some(rest) = english.strip_prefix("invalid source LoRA: ") {
        return Some(format!(
            "Некорректный исходный LoRA: {}",
            message(Language::Russian, rest)
        ));
    }
    if let Some(rest) = english.strip_prefix("invalid quality gate: ") {
        return Some(format!(
            "Некорректный порог качества: {}",
            message(Language::Russian, rest)
        ));
    }
    if let Some(name) = english.strip_suffix(" threshold must be between zero and one") {
        return Some(format!("Порог «{name}» должен быть от нуля до единицы"));
    }
    if let Some(count) = english.strip_suffix(" checkpoint(s)") {
        return Some(format!("контрольных точек: {count}"));
    }
    if let Some(rest) = english.strip_prefix("Enlarge plan preview only (no output file written): ")
    {
        return Some(format!(
            "Только предпросмотр плана увеличения (файл результата не записан): {rest}"
        ));
    }
    if let Some(rest) = english.strip_prefix("Clarity plan preview only (no output file written): ")
    {
        return Some(format!(
            "Только предпросмотр плана восстановления (файл результата не записан): {rest}"
        ));
    }
    if let Some(count) = english
        .strip_prefix("Narration plan preview only (no audio generated): ")
        .and_then(|rest| rest.strip_suffix(" segments"))
    {
        return Some(format!(
            "Только предпросмотр плана озвучания (аудио не создано): сегментов {count}"
        ));
    }
    if let Some(rest) = english.strip_prefix("Resume plan starts at ") {
        if let Some((stage, _)) = rest.split_once("; completed artifacts are retained") {
            return Some(format!(
                "Возобновление с этапа {}; готовые файлы сохранятся",
                message(Language::Russian, stage)
            ));
        }
    }
    if let Some(rest) = english.strip_prefix("Restricted policy gate: ") {
        return Some(format!("Проверка ограниченного контента: {rest}"));
    }
    if let Some(rest) = english.strip_prefix("Source LoRA: ") {
        return Some(format!("Исходный LoRA: {rest}"));
    }
    if let Some(count) = english.strip_suffix(" verified files") {
        return Some(format!("Проверенных файлов: {count}"));
    }
    if let Some(rest) =
        english.strip_prefix("Model files downloaded; descriptor finalization failed: ")
    {
        return Some(format!(
            "Файлы модели загружены; не удалось завершить создание описания: {rest}"
        ));
    }
    if let Some(rest) = english.strip_prefix("Downloading ") {
        return Some(format!("Загрузка {rest}"));
    }
    if let Some(rest) = english.strip_suffix(" required checksums verified") {
        return Some(format!("проверено обязательных контрольных сумм: {rest}"));
    }
    if let Some((downloaded, total)) = english.split_once(" of ") {
        return Some(format!("{downloaded} из {total}"));
    }
    if let Some(rest) = english.strip_suffix(" downloaded · total unknown") {
        return Some(format!("Загружено {rest} · общий размер неизвестен"));
    }
    if let Some((left, right)) = english.split_once(" · ") {
        let left = message(Language::Russian, left);
        let right = message(Language::Russian, right);
        return Some(format!("{left} · {right}"));
    }
    None
}

const TRANSLATIONS: &[(&str, &str)] = &[
    ("P2P / BitTorrent", "P2P / BitTorrent"),
    ("Pirate Face · P2P networking", "Pirate Face · P2P-сеть"),
    ("Enable P2P fallback download (Pirate Face / BitTorrent) when Hugging Face is unreachable", "Включить резервную P2P-загрузку (Pirate Face / BitTorrent), если Hugging Face недоступен"),
    ("Enable P2P seeding of downloaded models while MEAIS Chat is open (off by default)", "Включить P2P-раздачу скачанных моделей, пока открыт MEAIS Chat (по умолчанию выключена)"),
    ("Automatically pause seeding during GPU generation or training", "Автоматически приостанавливать раздачу во время генерации или обучения на GPU"),
    ("Enabling P2P seeding may share downloaded models over P2P (BitTorrent). Your IP address is visible to other peers in BitTorrent swarms. P2P seeding is opt-in and fully user-controlled. Enabling P2P seeding is recommended for users with unlimited internet.", "При включении P2P-раздачи скачанные модели могут передаваться другим участникам по P2P (BitTorrent). Ваш IP-адрес виден другим участникам роя BitTorrent. Раздача включается строго по желанию пользователя и полностью им контролируется. Рекомендуем включать P2P-раздачу только при безлимитном интернете."),
    ("Upload bandwidth limit (KiB/s)", "Лимит скорости отдачи (КиБ/с)"),
    ("Unlimited", "Без ограничений"),
    ("Seeding disabled", "Раздача выключена"),
    ("Seeding idle: no verified models with signed magnets", "Ожидание: нет проверенных моделей с подписанными magnet-ссылками"),
    ("Seeding", "Раздача"),
    ("Seeding paused for GPU work", "Раздача приостановлена на время работы GPU"),
    ("{}: {} | {}: {} | {}: {} | {}: {} KiB", "{}: {} | {}: {} | {}: {} | {}: {} КиБ"),
    ("Verified torrents", "Проверенные торренты"),
    ("Peers", "Участники"),
    ("Uploaded", "Отдано"),
    ("Upload speed", "Скорость отдачи"),
    ("Chat", "Чат"),
    ("Canvas Studio", "Холст"),
    ("LoRA Studio", "LoRA Studio"),
    ("Dub Studio", "Dub Studio"),
    ("Viewer", "Просмотр"),
    ("MEAIS Chat · local conversations", "MEAIS Chat · локальные диалоги"),
    ("Books · narration and drafting", "Books · озвучание и работа над текстом"),
    ("Canvas Studio · image generation", "Canvas Studio · генерация изображений"),
    ("LoRA Studio · image and voice adapters", "LoRA Studio · адаптеры для изображений и голоса"),
    ("Viewer · inspection and restoration", "Viewer · просмотр и восстановление"),
    ("Expand sidebar", "Развернуть панель"),
    ("Collapse sidebar", "Свернуть панель"),
    ("Job log", "Журнал задач"),
    ("Model Manager", "Менеджер моделей"),
    ("Theme", "Тема"),
    ("Theme & Settings", "Тема и настройки"),
    ("Open setup guide", "Открыть помощник настройки"),
    ("Open model sources", "Открыть источники моделей"),
    ("Quick command", "Быстрая команда"),
    ("Search studios, settings, and actions", "Поиск экранов, настроек и действий"),
    ("Collapse setup guide", "Свернуть помощник настройки"),
    ("Model Manager · MDL", "Менеджер моделей · MDL"),
    ("Bundled catalog serial", "Серийный номер встроенного каталога"),
    ("Hardware unavailable", "Оборудование недоступно"),
    ("GPU lock unreadable", "Не удалось прочитать блокировку GPU"),
    ("GPU lock free", "GPU свободен"),
    ("Cross-tab action queued", "Действие между экранами поставлено в очередь"),
    ("Viewer handoff received", "Данные из Viewer получены"),
    ("Session restored", "Сессия восстановлена"),
    ("Session saved", "Сессия сохранена"),
    ("Saved session discarded; new changes will be autosaved", "Сохранённая сессия удалена; новые изменения будут сохраняться автоматически"),
    ("Recovered the previous session after an unclean shutdown", "Предыдущая сессия восстановлена после некорректного завершения"),
    ("Wait for running jobs to finish before restoring a session", "Дождитесь завершения задач перед восстановлением сессии"),
    ("Wait for running jobs to finish before restoring", "Дождитесь завершения задач перед восстановлением"),
    ("Appearance, diagnostics, and GPU arbitration", "Внешний вид, диагностика и доступ к GPU"),
    ("Appearance & accessibility", "Внешний вид и доступность"),
    ("Graphite palette and interaction preferences", "Палитра Graphite и параметры взаимодействия"),
    ("Interface language", "Язык интерфейса"),
    ("Reduce motion", "Уменьшить анимацию"),
    ("Panel, tab, dialog, and notification transitions become instant.", "Переходы панелей, вкладок, окон и уведомлений станут мгновенными."),
    ("Session autosave", "Автосохранение сессии"),
    ("Restore the last session silently after a clean exit and with a notification after a crash", "После обычного выхода сессия восстанавливается автоматически, после сбоя — с уведомлением"),
    ("Autosave open projects", "Автоматически сохранять открытые проекты"),
    ("Interval (seconds)", "Интервал (секунды)"),
    ("Save session now", "Сохранить сессию"),
    ("Restore saved session", "Восстановить сохранённую сессию"),
    ("Discard saved session", "Удалить сохранённую сессию"),
    ("Paths & storage", "Пути и хранилище"),
    ("Details", "Подробности"),
    ("Hardware profile", "Конфигурация оборудования"),
    ("No discrete GPU reported; CPU workers remain available", "Дискретный GPU не обнаружен; обработка на CPU доступна"),
    ("Refresh hardware + GPU lock", "Обновить сведения об оборудовании и GPU"),
    ("GPU lock", "Блокировка GPU"),
    ("GPU lock is free", "GPU свободен"),
    ("Palette", "Палитра"),
    ("Maximally dark graphite · nuclear honey accents", "Тёмный графит · яркие медовые акценты"),
    ("Keyboard shortcuts", "Горячие клавиши"),
    ("Show shortcut guide", "Показать справку по клавишам"),
    ("Graphite surfaces · honey actions · 4/8 px grid", "Графитовые панели · медовые действия · сетка 4/8 px"),
    ("Use Ctrl+K to search studios, settings, and actions.", "Нажмите Ctrl+K для поиска экранов, настроек и действий."),
    ("Home", "Домашняя папка"),
    ("Models", "Модели"),
    ("Runtime", "Среда выполнения"),
    ("Cache", "Кэш"),
    ("State", "Состояние"),
    ("Driver", "Драйвер"),
    ("Holder", "Владелец"),
    ("Model", "Модель"),
    ("waiting requests", "запросов в ожидании"),
    ("Waiting", "Ожидание"),
    ("Canvas", "Холст"),
    ("Panel", "Панель"),
    ("Elevated", "Приподнятая панель"),
    ("Border", "Граница"),
    ("Primary text", "Основной текст"),
    ("Secondary text", "Дополнительный текст"),
    ("Honey", "Медовый"),
    ("Deep honey", "Тёмно-медовый"),
    ("Success", "Успешно"),
    ("Warning", "Предупреждение"),
    ("Error", "Ошибка"),
    ("Information", "Информация"),
    ("Close", "Закрыть"),
    ("Select", "Выбрать"),
    ("Run", "Выполнить"),
    ("No matching commands", "Подходящих команд нет"),
    ("Search studios, settings, and actions…", "Поиск экранов, настроек и действий…"),
    ("? opens this guide only when no text field is active.", "Клавиша ? открывает справку, только если текстовое поле не активно."),
    ("Open Chat", "Открыть чат"),
    ("Open Books", "Открыть книги"),
    ("Open Canvas Studio", "Открыть Холст"),
    ("Open LoRA Studio", "Открыть LoRA Studio"),
    ("Choose base LoRA...", "Выбрать базовый LoRA…"),
    ("Choose local file...", "Выбрать локальный файл…"),
    ("Local .safetensors underlay", "Локальный файл .safetensors базового LoRA"),
    ("SFW base · compact NSFW underlay is hidden", "SFW-база · компактный NSFW-слой скрыт"),
    ("Scale ", "Сила влияния "),
    ("Use compact base NSFW LoRA underlay", "Использовать компактный базовый NSFW LoRA"),
    ("Use installed compact preset", "Использовать установленный компактный пресет"),
    ("Add LoRA", "Добавить LoRA"),
    ("Remove", "Удалить"),
    ("Weight", "Вес"),
    ("Add from LoRA library", "Добавить из библиотеки LoRA"),
    ("Alpha (optional)", "Alpha (необязательно)"),
    ("Choose LoRA...", "Выбрать LoRA…"),
    ("Local LoRA .safetensors", "Локальный LoRA .safetensors"),
    ("Merged output .safetensors", "Результат объединения .safetensors"),
    ("Merging locally…", "Локальное объединение…"),
    ("Name (optional)", "Имя (необязательно)"),
    ("Preview merge plan", "Просмотреть план объединения"),
    ("Target rank", "Целевой ранг"),
    ("Voice LoRA", "Голосовой LoRA"),
    ("Image LoRA", "LoRA изображений"),
    ("Merge LoRAs", "Объединить LoRA"),
    ("NSFW mode (Images & LoRA Studio)", "NSFW-режим (Изображения и LoRA Studio)"),
    ("Character, style and merger tools with optimal defaults", "Персонажи, стили и объединение с оптимальными параметрами"),
    ("Voice preparation and adapter training", "Подготовка голоса и обучение адаптера"),
    ("Combine two or more local adapters into one .safetensors", "Объединить несколько локальных адаптеров в один файл .safetensors"),
    ("Open Dub Studio", "Открыть Dub Studio"),
    ("Open Viewer", "Открыть просмотр"),
    ("Toggle Model Manager", "Переключить менеджер моделей"),
    ("Toggle Theme & Settings", "Переключить тему и настройки"),
    ("Open quick command palette", "Открыть палитру быстрых команд"),
    ("Show keyboard shortcuts", "Показать горячие клавиши"),
    ("Toggle navigation sidebar", "Переключить панель навигации"),
    ("Toggle Setup guide", "Переключить помощник настройки"),
    ("Send chat prompt", "Отправить сообщение"),
    ("Close overlay", "Закрыть окно"),
    ("Conversations", "Диалоги"),
    ("Local sessions and branches", "Локальные сессии и ветки"),
    ("New conversation", "Новый диалог"),
    ("Create conversation", "Создать диалог"),
    ("No conversations yet", "Диалогов пока нет"),
    ("Start a private local conversation with a new chat.", "Начните приватный локальный диалог."),
    ("New chat", "Новый чат"),
    ("Untitled", "Без названия"),
    ("Stop", "Остановить"),
    ("Branch", "Ветка"),
    ("Root", "Корневая ветка"),
    ("Rename", "Переименовать"),
    ("Delete", "Удалить"),
    ("Delete the selected local conversation", "Удалить выбранный локальный диалог"),
    ("Conversation title", "Название диалога"),
    ("Begin a private, local conversation", "Начните приватный локальный диалог"),
    ("Sampling", "Параметры генерации"),
    ("Cancel", "Отмена"),
    ("Send", "Отправить"),
    ("Write a prompt for the local model…", "Введите запрос для локальной модели…"),
    ("Handoff", "Передать"),
    ("Send to Books", "Отправить в книги"),
    ("Send to Canvas", "Отправить в Canvas"),
    ("Send to Dub Studio", "Отправить в Dub Studio"),
    ("Open in Viewer", "Открыть в просмотре"),
    ("Image path for Viewer", "Путь к изображению для Viewer"),
    ("You", "Вы"),
    ("System", "Система"),
    ("Tool", "Инструмент"),
    ("Copy", "Копировать"),
    ("Thinking", "Думаю"),
    ("Message copied to clipboard", "Сообщение скопировано"),
    ("Conversation renamed", "Диалог переименован"),
    ("Create or select a conversation first", "Сначала создайте или выберите диалог"),
    ("Cancellation requested", "Отмена запрошена"),
    ("The local model returned an empty response", "Локальная модель вернула пустой ответ"),
    ("The chat worker disconnected unexpectedly", "Процесс чата неожиданно отключился"),
    ("Books", "Books"),
    ("Audiobook production and Plotweaver drafting", "Создание аудиокниг и работа с Plotweaver"),
    ("Plotweaver Studio", "Plotweaver Studio"),
    ("Audiobook Pipeline", "Аудиокнига"),
    ("Source document", "Исходный документ"),
    ("Ingest book", "Загрузить книгу"),
    ("Russian stress dictionary", "Словарь русских ударений"),
    ("Unicode normalization", "Нормализация Unicode"),
    ("No voice profile", "Нет голосового профиля"),
    ("Train voices in LoRA Studio", "Обучите голоса в LoRA Studio"),
    ("Chapters", "Главы"),
    ("Segment preview", "Предпросмотр фрагмента"),
    ("Normalization and stress are applied before synthesis", "Нормализация и ударения применяются перед синтезом"),
    ("Queue chapter narration", "Озвучить главу"),
    ("Narrate selected chapter", "Озвучить выбранную главу"),
    ("Resume narration", "Продолжить озвучание"),
    ("Audiobook output path", "Путь к аудиокниге"),
    ("Play / pause", "Воспроизведение / пауза"),
    ("Play / pause preview", "Воспроизведение / пауза предпросмотра"),
    ("Stop preview", "Остановить предпросмотр"),
    ("Assemble audiobook", "Собрать аудиокнигу"),
    ("Plan assembly", "Запланировать сборку"),
    ("Ingest a book to inspect chapters and build a narration queue.", "Загрузите книгу, чтобы просмотреть главы и подготовить озвучание."),
    ("Plotweaver project", "Проект Plotweaver"),
    ("Story bible, drafting, continuity, and export", "Мир истории, главы, связность и экспорт"),
    ("Title", "Название"),
    ("Genre", "Жанр"),
    ("New project", "Новый проект"),
    ("Premise", "Завязка"),
    ("Project JSON path", "Путь к JSON проекта"),
    ("Save", "Сохранить"),
    ("Load", "Загрузить"),
    ("Story bible", "Мир истории"),
    ("Characters, locations, and timeline", "Персонажи, места и хронология"),
    ("Name", "Имя"),
    ("Description", "Описание"),
    ("Add to story bible", "Добавить в мир истории"),
    ("Chapter drafting", "Работа над главами"),
    ("Add and revise manuscript chapters", "Добавление и редактирование глав рукописи"),
    ("Chapter title", "Название главы"),
    ("Chapter draft", "Черновик главы"),
    ("Add chapter", "Добавить главу"),
    ("Existing chapters", "Существующие главы"),
    ("Run continuity check", "Проверить связность"),
    ("Export path", "Путь экспорта"),
    ("Export manuscript", "Экспортировать рукопись"),
    ("Book ingested", "Книга загружена"),
    ("Create a voice profile before queuing narration", "Создайте голосовой профиль перед озвучанием"),
    ("Plotweaver project created", "Проект Plotweaver создан"),
    ("Plotweaver project loaded", "Проект Plotweaver загружен"),
    ("Plotweaver project saved", "Проект Plotweaver сохранён"),
    ("Choose a project JSON path before saving", "Укажите путь к JSON проекта перед сохранением"),
    ("Create a Plotweaver project first", "Сначала создайте проект Plotweaver"),
    ("MDL catalog, installation, integrity, and license gates", "Каталог MDL, установка, целостность и лицензии"),
    ("Refresh", "Обновить"),
    ("Installed model library", "Установленные модели"),
    ("Trained LoRAs", "Обученные LoRA"),
    ("Managed image and voice adapters, ready to export", "Управляемые адаптеры Image и Voice, готовые к экспорту"),
    ("Train an Image or Voice LoRA to see it here.", "Обучите Image или Voice LoRA, чтобы она появилась здесь."),
    ("Export trained LoRA", "Экспортировать обученную LoRA"),
    ("Export Image LoRA", "Экспорт Image LoRA"),
    ("The native save dialog is unavailable. Please use a supported desktop environment.", "Системный диалог сохранения недоступен. Используйте поддерживаемое окружение рабочего стола."),
    ("Export", "Экспорт"),
    ("Confirm delete", "Подтвердить удаление"),
    ("Delete this trained LoRA from the managed library? This cannot be undone.", "Удалить эту обученную LoRA из управляемой библиотеки? Это действие нельзя отменить."),
    ("Created", "Создана"),
    ("Image", "Image"),
    ("Select Delete again to confirm", "Нажмите Delete ещё раз для подтверждения"),
    ("Library scan failed: {error}", "Ошибка сканирования библиотеки: {error}"),
    ("Library entry disappeared before the operation.", "Запись библиотеки исчезла до выполнения операции."),
    ("Exported {name} to {path}", "Адаптер {name} экспортирован в {path}"),
    ("Export failed: {error}", "Ошибка экспорта: {error}"),
    ("Deleted {name} from the model library.", "Адаптер {name} удалён из библиотеки моделей."),
    ("Delete failed: {error}", "Ошибка удаления: {error}"),
    ("Voice adapters are saved to the managed Voice LoRA library. Export them from Model Manager.", "Адаптеры Voice сохраняются в управляемой библиотеке Voice LoRA. Экспортируйте их из Model Manager."),
    ("Signed catalog index.json", "Подписанный каталог index.json"),
    ("Verify + load catalog", "Проверить и загрузить каталог"),
    ("Filter models by name, ID, or kind", "Фильтр моделей по имени, ID или типу"),
    ("Download model file", "Загрузить файл модели"),
    ("HTTPS download with resumable transfer and SHA-256 verification", "Загрузка по HTTPS с возобновлением и проверкой SHA-256"),
    ("Model ID", "ID модели"),
    ("Download URL", "URL загрузки"),
    ("Destination", "Назначение"),
    ("Expected SHA-256", "Ожидаемый SHA-256"),
    ("Expected bytes (optional)", "Ожидаемый размер в байтах (необязательно)"),
    ("Start download", "Начать загрузку"),
    ("Available models", "Доступные модели"),
    ("Main models", "Основные модели"),
    ("Helper models", "Вспомогательные модели"),
    ("Bundled LoRAs", "Комплектные LoRA"),
    ("LoRAs", "Адаптеры LoRA"),
    ("User / Individual LoRAs", "Пользовательские LoRA"),
    ("Model details", "Сведения о модели"),
    ("Primary models, supporting tools, and LoRA adapters", "Основные модели, вспомогательные инструменты и адаптеры LoRA"),
    ("Primary language and image-generation models", "Основные языковые модели и модели генерации изображений"),
    ("Speech, transcription, separation, and other supporting models", "Речь, транскрипция, разделение аудио и другие вспомогательные модели"),
    ("Ready-to-use base underlays and bundled style adapters", "Готовые базовые подложки и комплектные стилевые адаптеры"),
    ("Trained and merged image or voice LoRAs, ready to export", "Обученные и объединённые Image или Voice LoRA, готовые к экспорту"),
    ("Adult-content adapter", "Адаптер для контента для взрослых"),
    ("General-content adapter", "Адаптер для обычного контента"),
    ("LoRA aliases", "Псевдонимы LoRA"),
    ("Click @alias to insert it into the prompt; it expands to the trigger when generated", "Нажмите @alias, чтобы добавить его в промпт; при генерации он заменится триггером"),
    ("Insert alias into prompt", "Вставить псевдоним в промпт"),
    ("No models installed", "Модели не установлены"),
    ("Load the signed catalog to discover models available for this workspace.", "Загрузите подписанный каталог, чтобы найти модели для этого рабочего пространства."),
    ("Load catalog", "Загрузить каталог"),
    ("Verify manifest + required file checksums", "Проверить манифест и контрольные суммы файлов"),
    ("Select an installed model to inspect it", "Выберите установленную модель для просмотра"),
    ("Other downloads", "Другие загрузки"),
    ("Model download queued", "Загрузка модели поставлена в очередь"),
    ("Installed", "Установлена"),
    ("Not installed", "Не установлена"),
    ("Cancel download", "Отменить загрузку"),
    ("Fits", "Подходит"),
    ("Tight", "Впритык"),
    ("Too large", "Слишком большая"),
    ("Setup guide", "Помощник настройки"),
    ("Automatic mode", "Автоматический режим"),
    ("Choose models and settings for this computer", "Подбор моделей и настроек для этого компьютера"),
    ("Manual settings", "Ручные настройки"),
    ("Detected hardware", "Обнаруженное оборудование"),
    ("CPU mode · no NVIDIA GPU detected", "Режим CPU · GPU NVIDIA не обнаружен"),
    ("CPU / low-memory fallback", "Резервный режим CPU / малого объёма памяти"),
    ("Recommended setup", "Рекомендуемая настройка"),
    ("Current setup", "Текущая настройка"),
    ("Canvas Studio image generation", "Генерация изображений в Холсте"),
    ("Voice training", "Обучение голоса"),
    ("Image LoRA training", "Обучение LoRA изображений"),
    ("Manual settings are active. Adjust the Advanced controls on the page.", "Включены ручные настройки. Измените дополнительные параметры на странице."),
    ("Model sources", "Источники моделей"),
    ("Curated mirrors first, public hub search second", "Сначала проверенные зеркала, затем поиск в открытом каталоге"),
    ("Filter our models", "Фильтр наших моделей"),
    ("Show all Hugging Face models", "Показать все модели Hugging Face"),
    ("Public metadata search only · no weights are downloaded", "Только поиск открытых метаданных · веса не загружаются"),
    ("Search Hugging Face", "Поиск Hugging Face"),
    ("Loading models…", "Загрузка моделей…"),
    ("No models found", "Модели не найдены"),
    ("Queued", "В очереди"),
    ("Running", "Выполняется"),
    ("Completed", "Завершено"),
    ("Failed", "Ошибка"),
    ("Cancelled", "Отменено"),
    ("ETA unknown", "Оставшееся время неизвестно"),
    ("Idle", "Ожидание"),
    ("Done", "Готово"),
    ("Waiting for training", "Ожидание обучения"),
    ("Progress pending", "Ожидание прогресса"),
    ("Loss curve", "График потерь"),
    ("Checkpoint samples", "Примеры контрольных точек"),
    ("No samples yet", "Примеров пока нет"),
    ("No loss values reported yet", "Значения потерь пока не поступали"),
    ("Pending", "Ожидает проверки"),
    ("Pass", "Пройдено"),
    ("Fail", "Не пройдено"),
    ("Training configuration", "Конфигурация обучения"),
    ("Likeness quality gates", "Проверки сходства"),
    ("Dataset scan", "Проверка набора данных"),
    ("Restricted-content policy", "Правила ограниченного контента"),
    ("Run Validate to evaluate this check", "Нажмите «Проверить» для выполнения проверки"),
    ("Run Validate to evaluate the declared model age", "Нажмите «Проверить» для оценки указанного возраста модели"),
    ("NSFW LoRA requires Model age 18 or more", "Для NSFW LoRA возраст модели должен быть не менее 18"),
    ("Set Model age to 18 or more.", "Укажите возраст модели не менее 18."),
    ("Declared age passed; photo age thresholds and the 15% tolerance run during training preflight", "Возраст указан; пороги возраста на фото и допуск 15% проверяются перед обучением"),
    ("General policy gate is ready", "Общая проверка правил готова"),
    ("No scanned dataset is available", "Проверенный набор данных недоступен"),
    ("Choose a dataset directory and run Scan + caption plan.", "Выберите папку набора данных и запустите проверку и план подписей."),
    ("Add at least 20 suitable images to the dataset.", "Добавьте в набор не менее 20 подходящих изображений."),
    ("Review the listed image issues before training.", "Перед обучением проверьте указанные проблемы изображений."),
    ("Choose and scan a valid dataset; restricted datasets need at least 20 images.", "Выберите и проверьте корректный набор; для ограниченного набора нужно не менее 20 изображений."),
    ("Choose an output directory different from the source LoRA.", "Выберите папку результатов, отличную от исходного LoRA."),
    ("Read the source LoRA and match its base model and rank.", "Прочитайте исходный LoRA и сопоставьте базовую модель и ранг."),
    ("Enable face training, full-figure training, or both.", "Включите обучение по лицу, по фигуре или оба варианта."),
    ("Set quality thresholds between zero and one.", "Укажите пороги качества от нуля до единицы."),
    ("Review the highlighted training fields.", "Проверьте выделенные поля обучения."),
    ("Make uncensored requires a scanned dataset containing images", "Режим без ограничений требует проверенный набор с изображениями"),
    ("Make uncensored requires a dataset containing images", "Режим без ограничений требует набор с изображениями"),
    ("dataset and output directories must be populated", "Укажите папки набора данных и результатов"),
    ("the output path must differ from the source LoRA", "Путь результатов должен отличаться от исходного LoRA"),
    ("face or full-figure training must be enabled", "Включите обучение по лицу или по фигуре"),
    ("rank, steps, and gradient accumulation must be greater than zero", "Ранг, число шагов и накопление градиента должны быть больше нуля"),
    ("learning rate must be a finite positive number", "Скорость обучения должна быть положительным конечным числом"),
    ("preview start must fit within training, and interval and count must be positive", "Начало предпросмотра должно быть в пределах обучения, а интервал и количество — положительными"),
    ("portrait strength must be a finite positive number", "Сила портрета должна быть положительным конечным числом"),
    ("LoRA v2 training configuration is valid", "Конфигурация обучения LoRA v2 корректна"),
    ("LoRA training validation failed", "Проверка настроек обучения LoRA не пройдена"),
    ("LoRA training is already running", "Обучение LoRA уже выполняется"),
    ("Voice name must contain a letter or number", "Имя голоса должно содержать букву или цифру"),
    ("Image generation is already running", "Генерация изображения уже выполняется"),
    ("Image generation validation failed", "Проверка настроек генерации не пройдена"),
    ("Voice training is already running", "Обучение голоса уже выполняется"),
    ("Dub Studio is already running", "Dub Studio уже выполняется"),
    ("Dub Studio checkpoint could not be loaded", "Не удалось загрузить контрольную точку Dub Studio"),
    ("Enter an image folder path, then run Open folder", "Введите путь к папке изображений и нажмите «Открыть папку»"),
    ("Select an image first", "Сначала выберите изображение"),
    ("Choose an existing image output", "Выберите существующий файл изображения"),
    ("Model ID, download URL, and destination are required", "Укажите ID модели, URL загрузки и назначение"),
    ("The last 500 completed, failed, and cancelled jobs", "Последние 500 завершённых, неудачных и отменённых задач"),
    ("Clear history", "Очистить журнал"),
    ("Copy history", "Копировать журнал"),
    ("Job history copied", "Журнал задач скопирован"),
    ("Finished jobs will appear here and remain available after restart.", "Завершённые задачи появятся здесь и сохранятся после перезапуска."),
    ("Outputs:", "Результаты:"),
    ("Retry", "Повторить"),
    ("Run with the saved parameters and current validation", "Запустить с сохранёнными параметрами и текущей проверкой"),
    ("Job history cleared", "Журнал задач очищен"),
    ("How to fix", "Как исправить"),
    ("Started", "Начато"),
    ("ended", "завершено"),
    ("Release to use these files", "Отпустите, чтобы использовать файлы"),
    ("Drop a dataset folder", "Перетащите папку набора данных"),
    ("Drop a folder or an image; the first suitable item sets the dataset path", "Перетащите папку или изображение; будет использован первый подходящий элемент"),
    ("Drop input media", "Перетащите исходное медиа"),
    ("Video or audio file; multiple drops use the first supported media file", "Видео- или аудиофайл; из нескольких будет выбран первый поддерживаемый"),
    ("Drop a dubbing project", "Перетащите проект дубляжа"),
    ("Checkpoint JSON; multiple drops use the first JSON file", "JSON контрольной точки; из нескольких будет выбран первый JSON"),
    ("Drop an image folder", "Перетащите папку изображений"),
    ("Drop a folder or an image; multiple drops use the first suitable item", "Перетащите папку или изображение; из нескольких будет выбран первый подходящий"),
    ("more", "ещё"),
    ("Fix", "Исправление"),
    ("ETA", "Осталось"),
    ("Elapsed", "Прошло"),
    ("Step", "Шаг"),
    ("step", "шаг"),
    ("Stage", "Этап"),
    ("Sample", "Пример"),
    ("Checkpoints saved", "Контрольных точек сохранено"),
    ("Latest loss", "Последние потери"),
    ("Loading", "Загрузка"),
    ("Context", "Контекст"),
    ("omitted", "пропущено"),
    ("tokens", "токенов"),
    ("Balanced", "Сбалансировано"),
    ("Creative", "Творчески"),
    ("Precise", "Точно"),
    ("Translation", "Перевод"),
    ("Drafting", "Черновик"),
    ("Custom", "Вручную"),
    ("paragraphs", "абзацев"),
    ("Assembly", "Сборка"),
    ("chapter markers", "меток глав"),
    ("Playback", "Воспроизведение"),
    ("Playing", "Воспроизводится"),
    ("Paused", "Пауза"),
    ("Stopped", "Остановлено"),
    ("Characters", "Персонажи"),
    ("Character", "Персонаж"),
    ("Locations", "Места"),
    ("Location", "Место"),
    ("Timeline events", "События хронологии"),
    ("Timeline event", "Событие хронологии"),
    ("Continuity", "Связность"),
    ("consistent", "связно"),
    ("yes", "да"),
    ("no", "нет"),
    ("Info", "Информация"),
    ("Critical", "Критично"),
    ("Saved entries", "Сохранено записей"),
    ("Catalog serial", "Серия каталога"),
    ("Entries", "Записей"),
    ("required", "обязателен"),
    ("License", "Лицензия"),
    ("About", "О программе"),
    ("Version", "Версия"),
    ("Repository", "Репозиторий"),
    ("License gate", "Проверка лицензии"),
    ("allowed", "разрешена"),
    ("review required", "нужна проверка"),
    ("Views", "Представления"),
    ("Our models", "Наши модели"),
    ("Verified snapshot", "Проверенный снимок"),
    ("works offline", "работает без сети"),
    ("Task filter", "Фильтр задачи"),
    ("Downloads", "Загрузки"),
    ("steps", "шагов"),
    ("guidance", "направление"),
    ("custom", "вручную"),
    ("precision", "точность"),
    ("Rank", "Ранг"),
    ("gradient accumulation", "накопление градиента"),
    ("Learning rate", "Скорость обучения"),
    ("alpha", "альфа"),
    ("epochs", "эпох"),
    ("Batch", "Пакет"),
    ("CPU / low memory", "CPU / мало памяти"),
    ("Output sent to Chat", "Результат отправлен в чат"),
    ("Send to Chat", "Отправить в чат"),
    ("dataset folder", "папка набора данных"),
    ("Canvas job", "Задание Canvas"),
    ("Prompt", "Запрос"),
    ("Negative prompt", "Негативный запрос"),
    ("Generation mode", "Режим генерации"),
    ("TextToImage", "Текст в изображение"),
    ("Img2Img", "Изображение в изображение"),
    ("Inpaint", "Дорисовка области"),
    ("RegionRefine", "Уточнение области"),
    ("Restyle", "Изменение стиля"),
    ("Outpaint", "Расширение холста"),
    ("Output format", "Формат результата"),
    ("Square", "Квадрат"),
    ("Portrait", "Портрет"),
    ("Landscape", "Альбомная"),
    ("Advanced", "Дополнительно"),
    ("Base model", "Базовая модель"),
    ("Seed", "Начальное число"),
    ("Sampler", "Сэмплер"),
    ("Scheduler", "Планировщик"),
    ("Signed provenance metadata", "Подписанные метаданные происхождения"),
    ("General", "Обычный"),
    ("Sexual", "Для взрослых"),
    ("Restricted adult", "Ограниченный 18+"),
    ("Generate image plan", "Подготовить генерацию"),
    ("Generate image", "Сгенерировать изображение"),
    ("Ready", "Готово"),
    ("seed", "начальное число"),
    ("Output gallery", "Галерея результатов"),
    ("Existing Canvas outputs and handoffs", "Результаты Canvas и передача между экранами"),
    ("Generated image path", "Путь к сгенерированному изображению"),
    ("Add output", "Добавить результат"),
    ("No generated outputs", "Нет сгенерированных результатов"),
    ("Generate an image plan or add an existing output to start a gallery.", "Подготовьте генерацию или добавьте существующее изображение в галерею."),
    ("Use as Canvas source", "Использовать как источник Canvas"),
    ("Image LoRA v2 training", "Обучение LoRA изображений v2"),
    ("Dataset checks, captions, likeness gates, and signatures", "Проверка набора, подписи к изображениям, сходство и цифровые подписи"),
    ("Training mode", "Режим обучения"),
    ("New LoRA", "Новый LoRA"),
    ("Continue training", "Продолжить обучение"),
    ("Fix / correct", "Исправление"),
    ("Make censored", "Сделать цензурированным"),
    ("Make uncensored", "Снять ограничения"),
    ("Source LoRA", "Исходный LoRA"),
    ("Existing LoRA .safetensors", "Существующий LoRA .safetensors"),
    ("Read source", "Прочитать источник"),
    ("Dataset", "Набор данных"),
    ("Dataset directory", "Папка набора данных"),
    ("Simple", "Простой"),
    ("Expert", "Экспертный"),
    ("Output directory", "Папка результатов"),
    ("Loads the source adapter and trains additional steps at a lower learning rate.", "Загружает исходный адаптер и продолжает обучение с меньшей скоростью."),
    ("Uses a small image-and-caption correction dataset.", "Использует небольшой набор изображений и подписей для исправления."),
    ("Trains the source adapter toward clothed outputs.", "Обучает исходный адаптер создавать изображения в одежде."),
    ("Requires a scanned image dataset and restricted-adult age checks.", "Требует проверенный набор изображений и проверку возраста для контента 18+."),
    ("Model age", "Возраст модели"),
    ("Not specified", "Не указан"),
    ("Enter a number", "Введите число"),
    ("Scan + caption plan", "Проверить и планировать подписи"),
    ("Face training", "Обучение по лицу"),
    ("Full-figure training", "Обучение по фигуре"),
    ("Select and scan a dataset with images to enable this action", "Выберите и проверьте набор с изображениями, чтобы включить действие"),
    ("Validate training", "Проверить обучение"),
    ("Start training", "Начать обучение"),
    ("Validation checklist", "Контрольный список"),
    ("Images", "Изображения"),
    ("entries with technical issues", "записей с техническими проблемами"),
    ("caption tasks", "задач подписания"),
    ("Incoming caption", "Полученная подпись"),
    ("LoRA training dashboard", "Панель обучения LoRA"),
    ("Ed25519 signature & file integrity", "Подпись Ed25519 и целостность файла"),
    ("LoRA verification record v2", "Запись проверки LoRA v2"),
    ("Record JSON path", "Путь к JSON записи"),
    ("Inspect record", "Проверить запись"),
    ("Trusted Ed25519 public key (hex)", "Доверенный открытый ключ Ed25519 (hex)"),
    ("Verify signature", "Проверить подпись"),
    ("LoRA safetensors path", "Путь к LoRA safetensors"),
    ("Verify file hash", "Проверить хеш файла"),
    ("trigger", "триггер"),
    ("Real person", "Реальный человек"),
    ("permission", "разрешение"),
    ("General policy gate: ready", "Общая проверка правил: готова"),
    ("LoRA v2 record is structurally valid; supply a trusted key to authenticate it", "Структура записи LoRA v2 корректна; укажите доверенный ключ для подтверждения"),
    ("Legacy LoRA record loaded", "Загружена запись LoRA старого формата"),
    ("Ed25519 signature verified with the trusted key", "Подпись Ed25519 подтверждена доверенным ключом"),
    ("LoRA file hash matches the signed record", "Хеш файла LoRA совпадает с подписанной записью"),
    ("LoRA file hash mismatch", "Хеш файла LoRA не совпадает"),
    ("Ed25519 public key must contain 32 bytes", "Открытый ключ Ed25519 должен содержать 32 байта"),
    ("Local media translation with resumable checkpoints", "Локальный перевод медиа с контрольными точками"),
    ("Source video", "Исходное видео"),
    ("Working directory", "Рабочая папка"),
    ("Source language", "Исходный язык"),
    ("Target language", "Целевой язык"),
    ("Auto", "Авто"),
    ("Create job plan", "Создать план задачи"),
    ("Existing ffprobe JSON output", "Существующий JSON ffprobe"),
    ("Load probe JSON", "Загрузить JSON анализа"),
    ("Media probe", "Анализ медиа"),
    ("Video", "Видео"),
    ("Audio", "Аудио"),
    ("Subtitles", "Субтитры"),
    ("unknown rate", "частота неизвестна"),
    ("channels", "каналов"),
    ("unknown language", "язык неизвестен"),
    ("Pipeline checkpoint", "Контрольная точка обработки"),
    ("Completed stages are preserved when resuming", "Завершённые этапы сохраняются при возобновлении"),
    ("Checkpoint JSON", "JSON контрольной точки"),
    ("Resume at", "Возобновить с этапа"),
    ("Plan resume", "Планировать возобновление"),
    ("Run pipeline", "Запустить обработку"),
    ("Reset job", "Сбросить задачу"),
    ("media file", "медиафайл"),
    ("project checkpoint", "контрольная точка проекта"),
    ("Active", "Активен"),
    ("Status", "Статус"),
    ("Stage progress", "Прогресс этапа"),
    ("Finished", "Завершено"),
    ("Produced artifacts", "Созданные файлы"),
    ("No produced artifact paths yet", "Пути к созданным файлам пока отсутствуют"),
    ("Source audio", "Исходный звук"),
    ("Vocals", "Вокал"),
    ("Accompaniment", "Аккомпанемент"),
    ("Dubbed dialogue", "Дублированный диалог"),
    ("Mixed audio", "Сведённый звук"),
    ("Output video", "Итоговое видео"),
    ("Provenance", "Происхождение"),
    ("Probe", "Анализ"),
    ("Extract audio", "Извлечение звука"),
    ("Separate stems", "Разделение дорожек"),
    ("ASR + speakers", "ASR + говорящие"),
    ("Voice TTS", "Синтез голоса"),
    ("Time align", "Синхронизация"),
    ("Mix audio", "Сведение звука"),
    ("Mux MKV", "Сборка MKV"),
    ("Dialogue timeline", "Шкала диалогов"),
    ("Inline transcript and spoken-duration budgets", "Редактирование текста и длительности речи"),
    ("speech", "речи"),
    ("reference clips", "образцов голоса"),
    ("chars", "символов"),
    ("syllables", "слогов"),
    ("Rebuild speaker totals", "Пересчитать показатели говорящих"),
    ("No dubbing project", "Нет проекта дубляжа"),
    ("Load a checkpoint to inspect its dialogue timeline and resume work.", "Загрузите контрольную точку, чтобы просмотреть диалоги и продолжить работу."),
    ("Load project", "Загрузить проект"),
    ("Media probe loaded", "Анализ медиа загружен"),
    ("Checkpoint loaded", "Контрольная точка загружена"),
    ("Checkpoint saved", "Контрольная точка сохранена"),
    ("Translation handoff added to the transcript editor", "Перевод добавлен в редактор текста"),
    ("The dubbing job is complete", "Задача дубляжа завершена"),
    ("Fast browsing, inspection, restoration, and conversion", "Быстрый просмотр, анализ, восстановление и конвертация"),
    ("Inspector", "Инспектор"),
    ("Image folder", "Папка изображений"),
    ("Recursive", "Рекурсивно"),
    ("Open folder", "Открыть папку"),
    ("NaturalName", "Естественный порядок"),
    ("ModifiedTime", "Время изменения"),
    ("Size", "Размер"),
    ("Dimensions", "Размеры"),
    ("Extension", "Расширение"),
    ("Toggle direction", "Изменить направление"),
    ("Visible", "Видимо"),
    ("Total", "Всего"),
    ("No folder open", "Папка не открыта"),
    ("Open an image folder to browse files and inspect their metadata.", "Откройте папку изображений для просмотра файлов и метаданных."),
    ("folder", "папка"),
    ("Viewer handoff queued", "Передача из просмотра поставлена в очередь"),
    ("Fit", "По размеру"),
    ("Rotate", "Повернуть"),
    ("Off", "Выкл."),
    ("SplitVertical", "Вертикальное разделение"),
    ("SplitHorizontal", "Горизонтальное разделение"),
    ("SideBySide", "Рядом"),
    ("Blink", "Мигание"),
    ("Slideshow", "Слайд-шоу"),
    ("Pause", "Пауза"),
    ("Checkerboard", "Шахматный фон"),
    ("Zoom", "Масштаб"),
    ("pan", "сдвиг"),
    ("rotation", "поворот"),
    ("Select an item to inspect", "Выберите элемент для просмотра"),
    ("ratio", "соотношение"),
    ("Format", "Формат"),
    ("Color profile", "Цветовой профиль"),
    ("not described", "не описан"),
    ("EXIF orientation", "Ориентация EXIF"),
    ("Histogram", "Гистограмма"),
    ("Luma histogram decoded", "Гистограмма яркости обработана"),
    ("hash", "хеш"),
    ("Enlarge", "Увеличение"),
    ("MDL upscaler ID", "ID модели увеличения MDL"),
    ("Enlarge output", "Результат увеличения"),
    ("Face enhance", "Улучшение лица"),
    ("Build Enlarge worker plan", "Подготовить план увеличения"),
    ("Clarity", "Чёткость"),
    ("SDR, non-generative restoration", "SDR, восстановление без генерации"),
    ("Clarity output", "Результат восстановления"),
    (
        "AV1 (auto hardware / SVT fallback)",
        "AV1 (автовыбор GPU / программный fallback)",
    ),
    (
        "HEVC (fast NVENC / AV1 fallback)",
        "HEVC (быстрый NVENC / fallback на AV1)",
    ),
    ("Preserve grain", "Сохранять зернистость"),
    ("interpolation and generated detail disabled", "интерполяция и генерация деталей отключены"),
    ("Build Clarity worker plan", "Подготовить план восстановления"),
    ("Batch convert", "Пакетная конвертация"),
    ("Run Clarity", "Запустить восстановление"),
    ("Convert images", "Конвертировать изображения"),
    ("Plan all indexed inputs without executing writes", "Планирование всех файлов без записи изменений"),
    ("Output", "Результат"),
    ("Preserve provenance", "Сохранять происхождение"),
    ("Dry run", "Пробный запуск"),
    ("Build batch plan", "Подготовить пакетный план"),
    (
        "Plan preview — live worker execution is not wired yet",
        "Только предпросмотр плана — выполнение задачи воркером ещё не подключено",
    ),
    ("Preview plan: Enlarge", "Предпросмотр плана: Увеличение"),
    ("Preview plan: Clarity", "Предпросмотр плана: Чёткость"),
    (
        "Preview plan: batch convert",
        "Предпросмотр плана: пакетная конвертация",
    ),
    (
        "Preview plan: narration queue",
        "Предпросмотр плана: очередь озвучания",
    ),
    ("Preview plan: assembly", "Предпросмотр плана: сборка"),
    ("Preview plan: image", "Предпросмотр плана: изображение"),
    ("Preview playback", "Предпросмотр воспроизведения"),
    ("Planned", "Запланировано"),
    ("Skipped", "Пропущено"),
    ("Prepare an audiobook voice adapter and inspect its training plan", "Подготовка голосового адаптера и плана обучения"),
    ("Dataset and adapter", "Набор данных и адаптер"),
    ("WAV clips with TXT sidecars or metadata.csv transcripts", "Фрагменты WAV с файлами TXT или текстами metadata.csv"),
    ("Long audio or a folder of clips — automatic slicing and transcription to 24 kHz FLAC", "Длинное аудио или папка с записями — автоматическая нарезка и расшифровка в FLAC 24 кГц"),
    ("Dataset folder or audio file", "Папка датасета или аудиофайл"),
    ("Choose audio file...", "Выбрать аудиофайл…"),
    ("Prepare dataset (slice + transcribe)", "Подготовить датасет (нарезка + расшифровка)"),
    ("Slicing audio and transcribing clips...", "Нарезка аудио и расшифровка фрагментов…"),
    ("Voice training completed and registered in model store", "Обучение голоса завершено, модель добавлена в хранилище"),
    ("Voice name", "Имя голоса"),
    ("Base model ID", "ID базовой модели"),
    ("Analyze and apply tempo tags", "Анализировать и применять метки темпа"),
    ("Scan dataset", "Проверить набор данных"),
    ("Start voice training", "Начать обучение голоса"),
    ("Save dry-run manifest", "Сохранить манифест проверки"),
    ("Register voice in Books", "Зарегистрировать голос в книгах"),
    ("Voice training dashboard", "Панель обучения голоса"),
    ("Clips", "Фрагменты"),
    ("minutes", "минут"),
    ("TXT sidecars", "файлов TXT"),
    ("metadata.csv rows", "строк metadata.csv"),
    ("Dry-run plan", "План пробного запуска"),
    ("No training process has been started", "Процесс обучения не запущен"),
    ("steps / epoch", "шагов / эпоху"),
    ("optimizer steps", "шагов оптимизатора"),
    ("Needed models", "Необходимые модели"),
    ("voice", "голос"),
    ("Tempo report", "Отчёт о темпе"),
    ("chars/s", "симв./с"),
    ("unmeasured", "не измерено"),
    ("clips", "фрагментов"),
    ("script tags", "меток текста"),
    ("Clips to reread", "Фрагменты для перечитывания"),
    ("Open viewer folder", "Открыть папку просмотра"),
    ("Open Job log", "Открыть журнал задач"),
    ("Open Theme & Settings", "Открыть тему и настройки"),
    ("Turn reduced motion off", "Включить анимацию"),
    ("Turn reduced motion on", "Уменьшить анимацию"),
    ("Cancel chat generation", "Отменить генерацию ответа"),
    ("Cancel image generation", "Отменить генерацию изображения"),
    ("Start image generation", "Начать генерацию изображения"),
    ("Cancel LoRA training", "Отменить обучение LoRA"),
    ("Start LoRA training", "Начать обучение LoRA"),
    ("Cancel voice training", "Отменить обучение голоса"),
    ("Cancel dubbing pipeline", "Отменить дубляж"),
    ("Start dubbing pipeline", "Запустить дубляж"),
    ("Cancel all model downloads", "Отменить все загрузки моделей"),
    ("Start configured model download", "Загрузить указанную модель"),
    ("Studios", "Экраны"),
    ("Actions", "Действия"),
    ("Panels", "Панели"),
    ("Jobs", "Задачи"),
    ("Settings", "Настройки"),
    ("Chat jobs", "Задачи чата"),
    ("Current studio", "Текущий экран"),
    ("Model jobs", "Задачи моделей"),
    ("Image generation", "Генерация изображения"),
    ("LoRA training", "Обучение LoRA"),
    ("Dub Studio pipeline", "Пайплайн Dub Studio"),
    ("Waiting for the Canvas worker", "Ожидание процесса Canvas"),
    ("Running training preflight", "Проверка перед обучением"),
    ("Waiting for the voice training worker", "Ожидание процесса обучения голоса"),
    ("Loading the checkpoint", "Загрузка контрольной точки"),
    ("Waiting for the download queue", "Ожидание очереди загрузки"),
    ("Image generation completed", "Генерация изображения завершена"),
    ("Image saved", "Изображение сохранено"),
    ("LoRA training completed", "Обучение LoRA завершено"),
    ("Voice training completed", "Обучение голоса завершено"),
    ("Voice worker completed in CPU baseline mode", "Процесс голоса завершил базовую проверку на CPU"),
    ("Voice adapter artifacts saved", "Файлы голосового адаптера сохранены"),
    ("Dub Studio pipeline completed", "Пайплайн Dub Studio завершён"),
    ("Dubbed video saved", "Дублированное видео сохранено"),
    ("Download verified", "Загрузка проверена"),
    ("The Canvas worker disconnected", "Процесс Canvas отключился"),
    ("The LoRA training worker disconnected", "Процесс обучения LoRA отключился"),
    ("The voice training worker disconnected", "Процесс обучения голоса отключился"),
    ("The dubbing worker disconnected", "Процесс дубляжа отключился"),
    ("The download worker disconnected", "Процесс загрузки отключился"),
    ("The operation was cancelled", "Операция отменена"),
    ("The model search worker disconnected", "Процесс поиска моделей отключился"),
    ("GiB RAM free", "ГиБ ОЗУ свободно"),
    ("Use Retry when you are ready to run the job again.", "Когда будете готовы, нажмите «Повторить»."),
    ("Free GPU memory, close other GPU workloads, or choose smaller image, batch, and model settings that fit 16 GB before retrying.", "Освободите память GPU, закройте другие задачи или уменьшите размер изображения, пакета и модели до 16 ГБ, затем повторите."),
    ("Verify the source URL and the expected SHA-256, then remove or replace the mismatched destination or partial download before retrying.", "Проверьте URL и ожидаемый SHA-256, удалите или замените несовпадающий файл и повторите загрузку."),
    ("Check the network connection and source URL, then retry the download.", "Проверьте сетевое соединение и URL, затем повторите загрузку."),
    ("Check that the saved input, model, dataset, and output paths exist and are accessible, then retry.", "Проверьте доступность сохранённых путей к исходным файлам, модели, набору и результатам, затем повторите."),
    ("Open LoRA Studio and correct the validation errors, including Model age, dataset, and training paths, before retrying.", "Откройте LoRA Studio и исправьте ошибки проверки: возраст модели, набор данных и пути обучения."),
    ("Check that Python, the MEAIS worker scripts, and the selected model are installed, then retry.", "Проверьте установку Python, скриптов MEAIS и выбранной модели, затем повторите."),
    ("Review the error and the saved input paths, correct the local environment, and then use Retry.", "Проверьте ошибку и сохранённые пути, исправьте локальное окружение и нажмите «Повторить»."),
    ("Restricted policy gate: ready", "Проверка ограниченного контента: готова"),
    ("Automatic hardware recommendation", "Параметры подобраны под обнаруженное оборудование и доступную память."),
    ("reject_failed must remain enabled", "Параметр reject_failed должен оставаться включённым"),
    ("sample preview path must be populated", "Укажите путь к изображению предпросмотра"),
    ("checkpoint path must be populated", "Укажите путь к контрольной точке"),
    ("Training", "Обучение"),
    ("Working", "Выполняется"),
    ("Preflight", "Предварительная проверка"),
    ("MEAIS first-run setup", "Первоначальная настройка MEAIS"),
    ("A local setup plan for this computer", "План локальной настройки для этого компьютера"),
    ("GPU check", "Проверка GPU"),
    ("Recommendations", "Рекомендации"),
    ("Examples", "Примеры"),
    ("Back", "Назад"),
    ("Next", "Далее"),
    ("Skip", "Пропустить"),
    ("Finish", "Завершить"),
    ("First-run setup", "Первоначальная настройка"),
    ("Check hardware, review recommendations, download selected components, or open examples.", "Проверьте оборудование, просмотрите рекомендации, загрузите выбранные компоненты или откройте примеры."),
    ("Open setup wizard", "Открыть мастер настройки"),
    ("Setup skipped", "Настройка пропущена"),
    ("Setup completed", "Настройка завершена"),
    ("MEAIS uses nvidia-smi to detect NVIDIA GPUs and available VRAM.", "MEAIS использует nvidia-smi для определения GPU NVIDIA и доступной видеопамяти."),
    ("GPU detection failed. You can continue with CPU-only setup and retry detection later.", "Не удалось определить GPU. Можно продолжить настройку в режиме CPU и повторить проверку позже."),
    ("No supported GPU was detected. CPU-only workers remain available; image generation and training will be slower.", "Поддерживаемый GPU не обнаружен. Обработка на CPU доступна; генерация изображений и обучение будут медленнее."),
    ("Total VRAM", "Всего видеопамяти"),
    ("Free VRAM", "Свободно видеопамяти"),
    ("available", "доступно"),
    ("Refresh hardware", "Обновить сведения об оборудовании"),
    ("Python", "Python"),
    ("Python found", "Python найден"),
    ("Checking Python", "Проверка Python"),
    ("Check again", "Проверить снова"),
    ("Install Python", "Установить Python"),
    ("Downloading", "Загрузка"),
    ("Verifying", "Проверка"),
    ("Installing Python", "Установка Python"),
    ("Python is required for image generation, audiobooks, dubbing and model training. No real Python was found.", "Python необходим для генерации изображений, аудиокниг, дубляжа и обучения моделей. Настоящий интерпретатор Python не найден."),
    ("Windows is pointing python.exe/python3.exe to the Microsoft Store stub.", "Windows направляет python.exe/python3.exe на заглушку Microsoft Store."),
    ("Install Python from python.org (https://www.python.org/downloads/windows/) and enable 'Add python.exe to PATH'. If the Store alias is in the way, turn off the python.exe and python3.exe app execution aliases in Settings > Apps > Advanced app settings > App execution aliases.", "Установите Python с python.org (https://www.python.org/downloads/windows/) и включите «Add python.exe to PATH». Если мешает псевдоним Store, отключите псевдонимы исполнения приложений python.exe и python3.exe в Параметры > Приложения > Дополнительные параметры приложений > Псевдонимы исполнения приложений."),
    ("A real Python is installed, but the Microsoft Store stub is still first on PATH for python.exe/python3.exe. Turn off the python.exe and python3.exe app execution aliases. MEAIS will use the real Python it found.", "Python установлен, но заглушка Microsoft Store по-прежнему находится первой в PATH для python.exe/python3.exe. Отключите псевдонимы исполнения приложений python.exe и python3.exe. MEAIS будет использовать найденный настоящий интерпретатор Python."),
    ("The 16 GB and 24 GB tiers target laptop RTX 4090 and RTX 3090 class hardware.", "Уровни 16 и 24 ГБ рассчитаны на ноутбучные RTX 4090 и видеокарты класса RTX 3090."),
    ("Below 16 GB VRAM: lighter settings and offload", "Менее 16 ГБ видеопамяти: облегчённые настройки и выгрузка"),
    ("16–23 GB VRAM: balanced local setup", "16–23 ГБ видеопамяти: сбалансированная локальная настройка"),
    ("24 GB or more VRAM: extra quality headroom", "24 ГБ видеопамяти и более: запас для более высокого качества"),
    ("Use quantized Z-Image-Turbo with CPU offload, smaller images, and one GPU job at a time.", "Используйте квантованную Z-Image-Turbo с выгрузкой на CPU, изображения меньшего размера и одну задачу GPU за раз."),
    ("The 16 GB Z-Image-Turbo preset fits 16 GB and leaves room for the existing chat and dubbing defaults when sections run one at a time.", "Пресет Z-Image-Turbo для 16 ГБ помещается в 16 ГБ и оставляет место для текущих моделей чата и дубляжа при последовательной работе разделов."),
    ("24 GB adds headroom for the Z-Image base model, larger images, and less aggressive offloading.", "24 ГБ дают запас для базовой модели Z-Image, изображений большего размера и менее интенсивной выгрузки."),
    ("Chat and dubbing keep their existing default models; run GPU-heavy sections separately.", "В чате и дубляже сохраняются текущие модели по умолчанию; ресурсоёмкие разделы GPU запускайте по отдельности."),
    ("The existing default chat model is retained.", "Текущая модель чата по умолчанию сохранена."),
    ("The existing default dubbing models are retained.", "Текущие модели дубляжа по умолчанию сохранены."),
    ("Nothing downloads until you press Download. Every transfer is cancellable, and Skip is always available.", "Ничего не загружается до нажатия «Загрузить». Любую передачу можно отменить, а кнопка «Пропустить» доступна всегда."),
    ("First-run setup downloads all required primary and companion models. Every transfer is verified and cancellable.", "При первом запуске загружаются все необходимые основные и дополнительные модели. Каждую загрузку можно отменить, все файлы проверяются."),
    ("Download", "Загрузить"),
    ("Size unknown", "Размер неизвестен"),
    ("No verified source for this default is in the bundled catalog. Install it through Model Manager; you can skip this step.", "Для этой модели по умолчанию нет проверенного источника во встроенном каталоге. Установите её через менеджер моделей или пропустите этот шаг."),
    ("Open a small local example or instruction. These actions do not download models, start training, or start generation.", "Откройте небольшой локальный пример или инструкцию. Эти действия не загружают модели и не запускают обучение или генерацию."),
    ("Load a short story prompt into Chat without sending it.", "Загрузить короткий запрос для рассказа в чат без отправки."),
    ("Load a short paragraph into Books without queuing narration.", "Загрузить короткий абзац в книги без постановки озвучания в очередь."),
    ("Load a landscape prompt and the recommended image settings without generating.", "Загрузить пейзажный запрос и рекомендуемые настройки изображения без генерации."),
    ("Open a general LoRA Studio setup with Model age 18; no dataset is scanned and no training starts.", "Открыть обычную настройку LoRA Studio с возрастом модели 18; набор данных не проверяется и обучение не запускается."),
    ("Open Dub Studio with instructions for an existing local video.", "Открыть Dub Studio с инструкцией для существующего локального видео."),
    ("Generate and open a small local sample image in Viewer.", "Создать и открыть небольшой локальный пример изображения в просмотре."),
    ("Open example", "Открыть пример"),
    ("Give me three ideas for a short story about a lighthouse.", "Предложи три идеи для короткого рассказа о маяке."),
    ("Example prompt loaded; nothing was sent.", "Пример запроса загружен; ничего не отправлено."),
    ("At dawn, the lighthouse keeper found a letter tucked beneath the door.", "На рассвете смотритель маяка нашёл письмо, просунутое под дверь."),
    ("Example text loaded; narration has not been queued.", "Пример текста загружен; озвучание не поставлено в очередь."),
    ("A quiet lighthouse on a rocky coast at sunrise, watercolor illustration.", "Тихий маяк на скалистом берегу на рассвете, акварельная иллюстрация."),
    ("Example prompt loaded; image generation was not started.", "Пример запроса загружен; генерация изображения не запущена."),
    ("Choose and scan a dataset, review Model age, then validate. Training was not started; NSFW modes still require Model age 18 or more.", "Выберите и проверьте набор данных, укажите возраст модели и выполните проверку. Обучение не запущено; для NSFW-режимов по-прежнему требуется возраст модели не менее 18."),
    ("Choose an existing video, create a job plan, and inspect the stages. No pipeline was started.", "Выберите существующее видео, создайте план задачи и просмотрите этапы. Обработка не запущена."),
    ("Generated example image opened locally.", "Созданный локально пример изображения открыт."),
    ("Runtime components", "Компоненты среды выполнения"),
    ("Missing managed runtimes install automatically", "Отсутствующие управляемые компоненты устанавливаются автоматически"),
    ("Installing", "Установка"),
    ("Already installed", "Уже установлено"),
    ("Waiting to install", "Ожидание установки"),
    ("Models for every tab", "Модели для всех разделов"),
    ("All companion models install automatically; hardware selects only the primary Chat and Canvas presets.", "Все дополнительные модели устанавливаются автоматически; оборудование определяет только основные предустановки для Чата и Холста."),
    ("Downloading or queued", "Загружается или в очереди"),
    ("Preparing download", "Подготовка загрузки"),
    ("Unavailable", "Недоступно"),
    ("Dub Studio · English–Russian translation", "Dub Studio · перевод с английского на русский"),
    ("Books · Russian accentuation", "Книги · русские ударения"),
    ("Books and Dub Studio · Russian voices", "Книги и Dub Studio · русские голоса"),
    ("LoRA Studio · training adapter", "LoRA Studio · адаптер обучения"),
    ("Dub Studio · speech recognition", "Dub Studio · распознавание речи"),
    ("Dub Studio · forced alignment", "Dub Studio · принудительное выравнивание"),
    ("Dub Studio · speaker diarization", "Dub Studio · диаризация спикеров"),
    ("Dub Studio and Books · TTS voice cloning", "Dub Studio и Книги · клонирование голоса TTS"),
    ("Books and Dub Studio · Russian stress-aware TTS", "Книги и Dub Studio · TTS с русскими ударениями"),
    ("Viewer/LoRA Studio · face detection", "Viewer и LoRA Studio · обнаружение лиц"),
    ("Viewer/LoRA Studio · image understanding", "Viewer и LoRA Studio · анализ изображений"),
    ("Viewer/LoRA Studio · image embeddings", "Viewer и LoRA Studio · векторные представления изображений"),
    ("Viewer/LoRA Studio · image similarity", "Viewer и LoRA Studio · поиск похожих изображений"),
    ("Viewer/LoRA Studio · age estimation", "Viewer и LoRA Studio · оценка возраста"),
    ("Viewer/LoRA Studio · age protection", "Viewer и LoRA Studio · проверка возраста"),
    ("Viewer/LoRA Studio · content safety", "Viewer и LoRA Studio · безопасность контента"),
    ("Viewer/LoRA Studio · vision-language analysis", "Viewer и LoRA Studio · визуально-языковой анализ"),
    ("LoRA Studio · automatic Z-Image training", "LoRA Studio · автоматическое обучение Z-Image"),
    ("Viewer/LoRA Studio · text correction", "Viewer и LoRA Studio · исправление текста"),
    ("Books PlotWeaver/Canvas · local writing companion", "Books и Canvas · помощник для литературного письма"),
    ("Dub Studio · audio separation (not in bundled catalog)", "Dub Studio · разделение аудио (отсутствует во встроенном каталоге)"),
    ("Required by default dubbing but no verified bundled catalog source exists", "Требуется для дубляжа, но проверенного источника во встроенном каталоге нет"),
    ("Not managed by this setup", "Не управляется этой установкой"),
    ("Installing verified Python 3.11", "Установка проверенного Python 3.11"),
    ("Installing sd-cli (Vulkan, then CPU fallback if needed)", "Установка sd-cli (Vulkan, при необходимости с переходом на CPU)"),
    ("Installing ffmpeg and ffprobe", "Установка ffmpeg и ffprobe"),
    ("The installer completed without discoverable ffmpeg and ffprobe", "Установщик завершил работу, но ffmpeg и ffprobe не обнаружены"),
    ("Install Python using your operating system package manager", "Установите Python с помощью менеджера пакетов вашей операционной системы"),
    ("The automatic Python installer is available on Windows only.", "Автоматический установщик Python доступен только в Windows."),
    ("The sd-cli installer disconnected unexpectedly", "Процесс установки sd-cli неожиданно отключился"),
    ("Python worker environment", "Окружение Python"),
    ("Installing Python worker environment", "Установка окружения Python"),
    ("Python worker environment installation failed", "Не удалось установить окружение Python"),
    ("The Python environment installer disconnected unexpectedly", "Установщик окружений Python неожиданно отключился"),
    ("Installing sd-cli", "Установка sd-cli"),
    ("Installing llama-server", "Установка llama-server"),
    ("llama-server installation completed", "Установка llama-server завершена"),
    ("llama-server installation failed", "Ошибка установки llama-server"),
    ("The llama-server installer disconnected unexpectedly", "Процесс установки llama-server неожиданно отключился"),
    ("LoRA Studio · compact NSFW base LoRA underlay", "LoRA Studio · компактная базовая NSFW LoRA"),
    ("Python installation failed", "Ошибка установки Python"),
    ("sd-cli installation completed", "Установка sd-cli завершена"),
    ("ffmpeg installation", "Установка ffmpeg"),
    ("Waiting for the ffmpeg installer", "Ожидание установщика ffmpeg"),
    ("Downloading and verifying ffmpeg", "Загрузка и проверка ffmpeg"),
    ("ffmpeg ready", "ffmpeg готов"),
    ("ffmpeg installation completed", "Установка ffmpeg завершена"),
    ("ffmpeg installation queued", "Установка ffmpeg поставлена в очередь"),
    ("ffmpeg installation is already running", "Установка ffmpeg уже выполняется"),
    ("The ffmpeg installer disconnected", "Процесс установки ffmpeg отключился"),
    ("This file already has a running download", "Загрузка этого файла уже выполняется"),
    ("Download requires explicit confirmation", "Для загрузки требуется явное подтверждение"),
    ("Export project archive", "Экспортировать архив проекта"),
    ("Project archive", "Архив проекта"),
    ("Bundle finished books, generated images, dubbed media, and metadata into one ZIP archive.", "Объединить готовые книги, созданные изображения, дублированные медиа и метаданные в один ZIP-архив."),
    ("Archive output path", "Путь к архиву результатов"),
    ("Project archive export", "Экспорт архива проекта"),
    ("Collecting finished outputs", "Сбор готовых результатов"),
    ("Project export queued", "Экспорт проекта поставлен в очередь"),
    ("Project export is already running", "Экспорт проекта уже выполняется"),
    ("Choose a project archive output path", "Укажите путь для архива проекта"),
    ("Project archive saved", "Архив проекта сохранён"),
    ("Project export cancelled", "Экспорт проекта отменён"),
    ("The project export worker disconnected", "Процесс экспорта проекта отключился"),
    ("Nothing is available to export. Add finished book, image, or dubbing outputs and try again.", "Нет доступных результатов для экспорта. Добавьте готовые книги, изображения или файлы дубляжа и повторите."),
    ("The project export was cancelled", "Экспорт проекта был отменён"),
    ("Expert Mode", "Режим эксперта"),
    ("Reasoning", "Рассуждение"),
    ("Live inference", "Инференс в реальном времени"),
    ("Temperature", "Температура"),
    ("N/A", "Н/Д"),
    ("CPU / N/A", "ЦП / Н/Д"),
    ("CPU experts", "Эксперты на ЦП"),
    ("RAM pressure unknown", "Нагрузка на ОЗУ неизвестна"),
    ("RAM tight", "ОЗУ ограничена"),
    ("RAM balanced", "ОЗУ достаточно"),
    ("RAM comfortable", "ОЗУ с запасом"),
    ("MoE RAM budget exceeded; use a smaller quant or context", "Превышен бюджет ОЗУ для MoE; выберите меньший квант или контекст"),
// --- LoRA Studio & Canvas Studio GUI polish ---
    ("Aspect ratio", "Формат кадра"),
    ("Choose dataset folder", "Указать папку датасета"),
    ("Choose folder...", "Изменить папку…"),
    ("Custom LoRA folder", "Своя папка для LoRA"),
    ("Description / notes", "Описание / комментарии"),
    ("LoRA Studio · individual LoRA training", "LoRA Studio · индивидуальное обучение LoRA"),
    ("Generate", "Создать"),
    ("Image prompt", "Описание изображения"),
    ("Image to image", "Из изображения в изображение"),
    ("Improve prompt", "Улучшить промпт"),
    ("Improved", "Улучшено"),
    ("LoRA (optional)", "LoRA (по желанию)"),
    ("LoRA name", "Название LoRA"),
    ("LoRA strength", "Сила LoRA"),
    (
        "No LoRAs found yet — trained LoRAs appear here automatically",
        "Обученных LoRA пока нет — они появятся здесь автоматически после обучения",
    ),
    ("Name, images and quality — the rest is automatic", "Название, изображения и качество — остальное автоматически"),
    ("None", "Без LoRA"),
    ("Individual LoRA", "Индивидуальная LoRA"),
    ("Images for training", "Изображения для обучения"),
    ("Precision", "Точность"),
    ("Quality", "Качество"),
    ("Region refine", "Уточнение области"),
    ("Reset to default folder", "Вернуть стандартную папку"),
    ("Saves to the standard LoRA library", "Сохранится в стандартную библиотеку LoRA"),
    ("Scan", "Сканировать"),
    ("Style, character, trigger words or notes", "Стиль, персонаж, ключевые слова или заметки"),
    ("Text to image", "Из текста в изображение"),
    ("Train", "Обучить"),
    ("Model name", "Название модели"),
    ("Generate images", "Генерация изображений"),
    ("Create images from text — quality and LoRA are ready by default", "Создавайте изображения по тексту — качество и LoRA уже настроены"),
    ("Optimal for your hardware", "Оптимальное под ваше железо"),
    ("Low", "Низкое"),
    ("Medium", "Среднее"),
    ("High", "Высокое"),
    ("Choose file...", "Выбрать файл…"),
    ("Choose video...", "Выбрать видео…"),
    ("Load model", "Загрузить модель"),
    ("Model ready", "Модель готова"),
    ("Model not loaded", "Модель не загружена"),
    ("Loading model...", "Загрузка модели…"),
    ("Unload model", "Выгрузить модель"),
    ("Model load failed", "Ошибка загрузки модели"),
    ("Video dubbing", "Дубляж видео"),
    ("Video dubbing and voice translation", "Перевод и озвучивание видео"),
    ("Dub Studio · resumable local pipelines", "Dub Studio · локальная обработка с возобновлением"),
    ("Start dubbing", "Начать дубляж"),
    ("Filter files", "Фильтр файлов"),
    ("Filter by file name…", "Фильтр по имени файла…"),
    ("Output folder", "Папка результатов"),
    ("Save folder", "Папка сохранения"),
    ("Input file", "Исходный файл"),
    ("No file selected", "Файл не выбран"),
    ("Choose a book file to start", "Выберите файл книги, чтобы начать"),
    ("Recommended for this computer", "Рекомендовано для этого компьютера"),
    ("Book file", "Файл книги"),
    ("Video file", "Видеофайл"),
    ("Enter path manually", "Ввести путь вручную"),
    ("Convert indexed images and write them to the output directory", "Конвертирует выбранные изображения и сохраняет их в папку результатов"),
    ("Human model status", "Статус модели"),
    ("Cancel model loading", "Отменить загрузку модели"),
    ("Ready to chat", "Готов к диалогу"),
    ("The model will load automatically when you send a message.", "Модель загрузится автоматически при отправке первого сообщения."),
    ("Voice", "Голос"),
    ("Show advanced technical settings and paths", "Показать расширенные технические параметры и пути"),
    ("Model unloaded", "Модель выгружена"),
    ("Load chat model", "Загрузить модель чата"),
    ("Unload chat model", "Выгрузить модель чата"),
    ("Choose a video file to start", "Выберите видеофайл, чтобы начать"),
    ("Video dubbing ready", "Готово к дубляжу"),
    ("All files", "Все файлы"),
    ("Start narration", "Начать озвучание"),
    ("Audiobook", "Аудиокнига"),
    ("Verify model files", "Проверить файлы модели"),
    ("Job restarted", "Задача запущена повторно"),
    ("Filter models by name…", "Фильтр моделей по названию…"),
    ("Prompt improved", "Промпт улучшен"),
    ("Prompt is already detailed — ready to generate", "Промпт уже подробный — можно создавать изображение"),
    ("Write a few words describing the image first", "Сначала напишите пару слов о том, какое изображение вы хотите"),
    ("Auto-Dataset Wizard", "Автоподготовка датасета"),
    ("Filter raw photos, auto-caption them, and fill the training dataset path", "Отберите исходные фото, создайте описания и заполните путь к датасету обучения"),
    ("Raw photos folder", "Папка исходных фото"),
    ("Prepared output folder", "Папка готового датасета"),
    ("Trigger token", "Триггер-токен"),
    ("e.g. sks person", "например, sks person"),
    ("Resolution", "Разрешение"),
    ("Prepare Dataset", "Подготовить датасет"),
    ("Preparing dataset…", "Подготовка датасета…"),
    ("Scanned", "Проверено"),
    ("Accepted", "Принято"),
    ("Rejected", "Отклонено"),
    ("Blurry", "Размытые"),
    ("Duplicate", "Дубликаты"),
    ("Low resolution", "Низкое разрешение"),
    ("Corrupt", "Повреждённые"),
    ("Outlier face", "Постороннее лицо"),
    ("Clothed", "Одетые"),
    ("Unclothed", "Обнажённые"),
    ("Partial", "Частично"),
    ("Use as training dataset", "Использовать для обучения"),
    ("Editable captions", "Редактируемые описания"),
    ("Save caption", "Сохранить описание"),
    ("Saved", "Сохранено"),
    ("Expert settings", "Расширенные настройки"),
    ("Filter blurry images", "Отфильтровывать размытые фото"),
    ("Blur threshold", "Порог резкости"),
    ("Adult content context", "Контекст контента 18+"),
    (
        "Folder already contains captions — ready to train directly",
        "Папка уже содержит описания — можно сразу обучать",
    ),
    (
        "Folder will be filtered and captioned automatically",
        "Папка будет автоматически отобрана и снабжена описаниями",
    ),
];

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn lookup_works_for_both_languages() {
        assert_eq!(t(Language::English, "Chat"), "Chat");
        assert_eq!(t(Language::Russian, "Chat"), "Чат");
        assert_eq!(t(Language::Russian, "Canvas Studio"), "Холст");
        assert_eq!(t(Language::Russian, "LoRA Studio"), "LoRA Studio");
        assert_eq!(t(Language::Russian, "Open Canvas Studio"), "Открыть Холст");
        assert_eq!(
            t(Language::Russian, "Open LoRA Studio"),
            "Открыть LoRA Studio"
        );
        assert_eq!(
            t(Language::Russian, "NSFW LoRA requires Model age 18 or more"),
            "Для NSFW LoRA возраст модели должен быть не менее 18"
        );
        assert_eq!(
            message(Language::Russian, "Indexed 12 files"),
            "Файлов проиндексировано: 12"
        );
        assert_eq!(
            message(
                Language::Russian,
                "invalid model age: NSFW LoRA requires Model age 18 or more"
            ),
            "Некорректный возраст модели: Для NSFW LoRA возраст модели должен быть не менее 18"
        );
    }

    #[test]
    fn every_english_key_has_a_nonempty_russian_translation() {
        let mut keys = BTreeSet::new();
        for (english, russian) in TRANSLATIONS {
            assert!(!english.trim().is_empty());
            assert!(!russian.trim().is_empty(), "missing Russian: {english}");
            assert!(keys.insert(*english), "duplicate English key: {english}");
            assert_eq!(t(Language::English, english), *english);
            assert_eq!(t(Language::Russian, english), *russian);
        }
    }

    #[test]
    fn locale_detection_accepts_russian_regional_variants() {
        assert_eq!(
            Language::from_locale(Some("ru_RU.UTF-8")),
            Language::Russian
        );
        assert_eq!(Language::from_locale(Some("RU-BY")), Language::Russian);
        assert_eq!(
            Language::from_locale(Some("en_US.UTF-8")),
            Language::English
        );
        assert_eq!(Language::from_locale(Some("de_DE")), Language::English);
        assert_eq!(Language::from_locale(None), Language::English);
    }

    #[test]
    fn static_ui_calls_have_russian_translations() {
        let sources = [
            include_str!("setup_wizard.rs"),
            include_str!("commands.rs"),
            include_str!("shell.rs"),
            include_str!("shortcuts.rs"),
            include_str!("ui/drop_zone.rs"),
            include_str!("ui/job_progress.rs"),
            include_str!("ui/model_card.rs"),
            include_str!("ui/thumbnail.rs"),
            include_str!("ui/toast.rs"),
            include_str!("ui/training.rs"),
            include_str!("ui/validation.rs"),
            include_str!("views/about.rs"),
            include_str!("views/auto_dataset.rs"),
            include_str!("views/books.rs"),
            include_str!("views/chat.rs"),
            include_str!("views/command_palette.rs"),
            include_str!("views/dubbing.rs"),
            include_str!("views/images.rs"),
            include_str!("views/lora_merge.rs"),
            include_str!("views/job_log.rs"),
            include_str!("views/models.rs"),
            include_str!("views/p2p.rs"),
            include_str!("views/right_panel.rs"),
            include_str!("views/settings.rs"),
            include_str!("views/setup_wizard.rs"),
            include_str!("views/viewer.rs"),
            include_str!("views/voices.rs"),
        ];
        for source in sources {
            for marker in [
                "tr(\"",
                "t(language, \"",
                "t(state.settings.language, \"",
                "t(self.state.settings.language, \"",
            ] {
                let mut rest = source;
                while let Some(start) = rest.find(marker) {
                    rest = &rest[start + marker.len()..];
                    let end = rest.find('"').expect("closed translation string");
                    let key = &rest[..end];
                    assert!(
                        TRANSLATIONS.iter().any(|(english, _)| *english == key),
                        "missing Russian catalog entry for {key}"
                    );
                    rest = &rest[end + 1..];
                }
            }
        }
    }

    #[test]
    fn plan_preview_banner_labels_and_notices_have_russian_translations() {
        let banner = crate::views::PLAN_PREVIEW_BANNER_TEXT;
        assert_ne!(t(Language::Russian, banner), banner);
        for label in [
            "Preview plan: Enlarge",
            "Preview plan: Clarity",
            "Preview plan: batch convert",
            "Preview plan: narration queue",
            "Preview plan: assembly",
            "Preview plan: image",
            "Preview playback",
        ] {
            assert_ne!(
                t(Language::Russian, label),
                label,
                "untranslated label: {label}"
            );
        }
        for notice in [
            "Enlarge plan preview only (no output file written): 4× · /tmp/a.png",
            "Clarity plan preview only (no output file written): /tmp/a.png",
            "Batch plan preview only (no output files written): 3 planned, 1 skipped",
            "Assembly plan preview only (no audiobook file written): 12.5 minutes",
            "Narration plan preview only (no audio generated): 7 segments",
            "Canvas plan preview only (job abc valid, no image generated)",
        ] {
            let russian = message(Language::Russian, notice);
            assert_ne!(russian, notice, "untranslated notice: {notice}");
            assert!(
                russian.contains("предпросмотр"),
                "unexpected Russian text: {russian}"
            );
        }
    }

    #[test]
    fn language_codes_are_stable() {
        assert_eq!(Language::parse("en"), Ok(Language::English));
        assert_eq!(Language::parse("ru"), Ok(Language::Russian));
        assert!(Language::parse("english").is_err());
        assert_eq!(Language::Russian.toggled(), Language::English);
    }
}
