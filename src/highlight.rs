//! File type detection と syntax highlighting actor。
//!
//! `syntect::ParseState` / `HighlightState` は worker 間を移動させず、専用 actor thread が所有する。
//! AppState へ返すのは thread-independent な byte span と RGB/style bit だけである。diff background、
//! search、intraline の precedence は renderer が合成し、この module は source foreground だけを
//! 提供する。Built-in `SyntaxSet`/`ThemeSet`はworker lifetimeのimmutable program assetであり、256 MiB
//! derived-data partitionには含めない。Requestごとのparse state、synthetic line、region/span Vecだけを
//! `DecorationWorkspace`へ計上する。

use std::cmp::Ordering;
use std::collections::{HashMap, VecDeque};
use std::mem::size_of;
use std::ops::Range;
use std::path::Path;
use std::rc::Rc;
use std::sync::{Arc, OnceLock};
use std::thread;

use crossbeam_channel::{Receiver, Sender, TrySendError, bounded};
use syntect::highlighting::{
    FontStyle, HighlightIterator, HighlightState, Highlighter, Style, ThemeSet,
};
use syntect::parsing::{
    ParseState, Regex as SyntaxRegex, Region as SyntaxRegion, Scope, ScopeStack, ScopeStackOp,
    SyntaxReference, SyntaxSet,
};
use thiserror::Error;

use crate::cli::ThemeChoice;
use crate::derived_memory::{DerivedMemoryLease, DerivedMemoryLedger, DerivedMemoryPool};
use crate::text::MAX_SYNTAX_LINE_BYTES;

const SYNTAX_STATE_BASE_BYTES: usize = 64 * 1024;
pub(crate) const MAX_CONTINUATION_INFERENCE_LINES: usize = 32;

/// Syntax style を renderer へ渡す immutable span。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SyntaxSpan {
    /// Request line のoriginal UTF-8 byte range。synthetic newlineは含まない。
    pub byte_range: Range<usize>,
    pub foreground: (u8, u8, u8),
    pub bold: bool,
    pub italic: bool,
    pub underline: bool,
}

/// 1 logical source line の highlight 結果。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HighlightedLine {
    Styled(Vec<SyntaxSpan>),
    Plain,
}

/// 同じ文法状態から繰り返す行は、論理行内の相対位置も含めて span を共有できる。
/// 公開後の span は変更せず、行ごとの intraline は別に保持する。
pub(crate) enum SyntaxSpans {
    Owned(Vec<SyntaxSpan>),
    Shared(Arc<SharedSyntaxSpans>),
}

pub(crate) struct SharedSyntaxSpans {
    spans: Box<[SyntaxSpan]>,
    capacity: usize,
}

impl SyntaxSpans {
    const SHARED_OVERHEAD: usize = 2 * size_of::<usize>() + size_of::<SharedSyntaxSpans>();

    pub(crate) fn capacity(&self) -> usize {
        match self {
            Self::Owned(spans) => spans.capacity(),
            Self::Shared(entry) => entry.capacity,
        }
    }

    fn into_shared(self) -> Self {
        let Self::Owned(spans) = self else {
            return self;
        };
        let capacity = spans.capacity();
        // 共有しても result pool には元の Vec の capacity を行ごとに課金し、
        // ヒットの有無や whitespace の切り替えで後続行の省略境界を変えない。
        if (capacity - spans.len()) * size_of::<SyntaxSpan>() < Self::SHARED_OVERHEAD {
            return Self::Owned(spans);
        }
        Self::Shared(Arc::new(SharedSyntaxSpans {
            spans: spans.into_boxed_slice(),
            capacity,
        }))
    }
}

impl Clone for SyntaxSpans {
    fn clone(&self) -> Self {
        match self {
            Self::Owned(spans) => {
                let mut copy = Vec::with_capacity(spans.capacity());
                copy.extend_from_slice(spans);
                Self::Owned(copy)
            }
            Self::Shared(entry) => Self::Shared(Arc::clone(entry)),
        }
    }
}

impl Default for SyntaxSpans {
    fn default() -> Self {
        Self::Owned(Vec::new())
    }
}

impl std::ops::Deref for SyntaxSpans {
    type Target = [SyntaxSpan];

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Owned(spans) => spans,
            Self::Shared(entry) => &entry.spans,
        }
    }
}

impl std::fmt::Debug for SyntaxSpans {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self[..].fmt(f)
    }
}

impl PartialEq for SyntaxSpans {
    fn eq(&self, other: &Self) -> bool {
        self[..] == other[..]
    }
}

impl Eq for SyntaxSpans {}

/// Span は diff marker を含む論理行座標。所有権と一緒に出力容量分の lease を移す。
#[derive(Debug, Default)]
pub(crate) struct BudgetedHighlightedLine {
    spans: SyntaxSpans,
    lease: Option<DerivedMemoryLease>,
}

impl BudgetedHighlightedLine {
    pub(crate) fn into_parts(self) -> (SyntaxSpans, Option<DerivedMemoryLease>) {
        (self.spans, self.lease)
    }
}

/// Syntax actor へ渡す hunk 単位の request。
#[derive(Clone, Debug)]
pub struct SyntaxRequest {
    /// Reflow/document replacement後のstale responseを捨てるための世代。
    pub generation: u64,
    /// 同一世代内でrequestとresponseを対応付けるID。
    pub request_id: u64,
    /// File type判定だけに使うGit由来のpath。repository fileは開かない。
    pub path: Option<String>,
    /// Pathで判定できない場合の追加/context側先頭行。shebang以外は判定に使わない。
    pub first_line: Option<String>,
    /// 同じside・hunkに属し、先頭からparse stateを連続させるlogical line列。
    pub lines: Arc<[String]>,
    pub theme: ThemeChoice,
}

/// Syntax actor から main state へ返す result。
#[derive(Clone, Debug)]
pub struct SyntaxResponse {
    /// Requestから複写し、main state側でstale判定に使う世代。
    pub generation: u64,
    /// Requestから複写した対応ID。
    pub request_id: u64,
    /// Line順のspan列。worker panicは`Err`となり、actor自体は次のrequestを受け付ける。
    pub result: Result<Vec<HighlightedLine>, HighlightError>,
}

/// Highlight setup または grammar evaluation の failure。
#[derive(Clone, Debug, Error)]
pub enum HighlightError {
    #[error("built-in syntax set does not contain Plain Text")]
    MissingPlainText,
    #[error("built-in theme `{0}` is unavailable")]
    MissingTheme(&'static str),
    #[error("syntax highlighting failed: {0}")]
    Syntect(String),
    #[error("syntax worker could not start: {0}")]
    WorkerSpawn(String),
    #[error("syntax worker panicked")]
    WorkerPanicked,
    #[error("syntax decoration workspace is exhausted")]
    WorkspaceBudgetExceeded,
}

/// 専用 syntax thread の request handle。
pub struct SyntaxWorker {
    requests: Sender<SyntaxRequest>,
    pub responses: Receiver<SyntaxResponse>,
}

impl SyntaxWorker {
    /// Bounded queue を持つ actor を開始する。
    ///
    /// OS がthreadを作れない場合はhandleを返さず、callerがinteractive起動をerrorへ写せる。queueが
    /// 満杯の場合は[`Self::try_submit`]がrequestを返し、callerがviewport優先順位を更新する。
    pub fn spawn(queue_capacity: usize) -> Result<Self, HighlightError> {
        let (request_tx, request_rx) = bounded::<SyntaxRequest>(queue_capacity.max(1));
        let (response_tx, response_rx) = bounded::<SyntaxResponse>(queue_capacity.max(1));
        thread::Builder::new()
            .name("git-ultrapager-syntax".to_owned())
            .spawn(move || syntax_actor(request_rx, response_tx))
            .map_err(|error| HighlightError::WorkerSpawn(error.to_string()))?;
        Ok(Self {
            requests: request_tx,
            responses: response_rx,
        })
    }

    /// Request を待たずにenqueueする。
    ///
    /// Queue満杯またはworker切断時は所有権をcallerへ返す。callerは待機せず、次のviewport requestを
    /// 優先するか、切断をtask failureとして扱う。
    pub fn try_submit(&self, request: SyntaxRequest) -> Result<(), SyntaxRequest> {
        match self.requests.try_send(request) {
            Ok(()) => Ok(()),
            Err(TrySendError::Full(request) | TrySendError::Disconnected(request)) => Err(request),
        }
    }
}

fn syntax_actor(requests: Receiver<SyntaxRequest>, responses: Sender<SyntaxResponse>) {
    while let Ok(request) = requests.recv() {
        let generation = request.generation;
        let request_id = request.request_id;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let ascii = request.lines.iter().all(|line| line.is_ascii());
            SyntaxEngine::for_input(ascii)?.highlight(&request)
        }))
        .unwrap_or(Err(HighlightError::WorkerPanicked));
        if responses
            .send(SyntaxResponse {
                generation,
                request_id,
                result,
            })
            .is_err()
        {
            break;
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct SyntaxEngine {
    subset: &'static [String],
    syntaxes: &'static SyntaxSet,
    assets: &'static SyntaxAssets,
}

/// Build時に内部seed entryを追加したprocess-wide asset。
///
/// Seedはsanitized sourceに現れないNUL prefixでだけ到達でき、通常sessionのgrammar動作を変えない。
/// Runtimeは生成済みdumpを1回deserializeし、actorと同期decoratorはimmutable setを共有する。
struct SyntaxAssets {
    themes: ThemeSet,
    continuation_candidates: HashMap<Scope, Vec<ContinuationCandidate>>,
    /// Baseline grammarがdelimiter位置をこのscope内として読む場合、文字列自体は外側contextを閉じない。
    opaque_scope_prefixes: [Scope; 2],
}

type SyntaxMetadata = (ThemeSet, HashMap<Scope, Vec<ContinuationCandidate>>);

#[derive(serde::Deserialize)]
struct ContinuationCandidate {
    marker: String,
    opener_patterns: Vec<SyntaxRegex>,
    exit_patterns: Vec<SyntaxRegex>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ExitEvidence {
    start: usize,
    consumed: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ContinuationScore {
    convergence_line: usize,
    exit: ExitEvidence,
    opener_consumed: usize,
}

impl ContinuationScore {
    /// 長いdelimiterを先に選び、同じ消費長なら早く通常stateへ戻る候補を選ぶ。
    /// `* `prefixではsyntheticな`/**`を長く消費するopenerを優先し、JSDoc固有の
    /// markupを通常block commentへ丸めない。残りも同じ場合は行内の早いexitを選ぶ。
    fn strength_cmp(self, other: Self) -> Ordering {
        self.exit
            .consumed
            .cmp(&other.exit.consumed)
            .then_with(|| other.convergence_line.cmp(&self.convergence_line))
            .then_with(|| self.opener_consumed.cmp(&other.opener_consumed))
            .then_with(|| other.exit.start.cmp(&self.exit.start))
    }
}

impl ExitEvidence {
    /// 同じ行で複数contextが閉じる場合は、delimiterを長く消費するregexを強い証拠とする。
    /// 消費長も同じなら早い位置のmatchを選び、別delimiter内のsuffixだけに一致した候補を落とす。
    fn strength_cmp(self, other: Self) -> Ordering {
        self.consumed
            .cmp(&other.consumed)
            .then_with(|| other.start.cmp(&self.start))
    }
}

impl ContinuationCandidate {
    /// 同じstackをpush/setするgrammar規則がvisible source内で成立するかを返す。
    fn has_visible_opener(&self, lines: &[String], line_with_newline: &mut String) -> bool {
        lines
            .iter()
            .any(|line| self.opener_matches(line, line_with_newline))
    }

    fn opener_matches(&self, line: &str, line_with_newline: &mut String) -> bool {
        line_with_newline.clear();
        line_with_newline.push_str(line);
        line_with_newline.push('\n');
        self.opener_patterns
            .iter()
            .any(|pattern| pattern.search(line_with_newline, 0, line_with_newline.len(), None))
    }

    fn opener_evidence(
        &self,
        line: &str,
        line_with_newline: &mut String,
        region: &mut SyntaxRegion,
    ) -> Option<ExitEvidence> {
        line_with_newline.clear();
        line_with_newline.push_str(line);
        line_with_newline.push('\n');
        strongest_pattern_evidence(&self.opener_patterns, line_with_newline, region)
    }

    /// `* `だけが続くprefix用に、grammar上のblock-comment contextかをsynthetic delimiterで判定する。
    fn is_block_comment(&self, line_with_newline: &mut String, region: &mut SyntaxRegion) -> bool {
        ["/**", "/*"]
            .into_iter()
            .any(|opener| self.opener_matches(opener, line_with_newline))
            && self
                .exit_evidence(" */", line_with_newline, region)
                .is_some_and(|evidence| evidence.consumed >= 2)
    }

    fn exit_evidence(
        &self,
        line: &str,
        line_with_newline: &mut String,
        region: &mut SyntaxRegion,
    ) -> Option<ExitEvidence> {
        line_with_newline.clear();
        line_with_newline.push_str(line);
        line_with_newline.push('\n');
        strongest_pattern_evidence(&self.exit_patterns, line_with_newline, region)
    }

    fn last_exit_line(
        &self,
        lines: &[String],
        last_occurrences: &[usize],
        line_with_newline: &mut String,
        region: &mut SyntaxRegion,
    ) -> Option<usize> {
        if self.exit_patterns.is_empty() || last_occurrences.is_empty() {
            return None;
        }
        // 先頭行でexit regexが成立する候補は、missing openerの継続より通常の一時contextである
        // 可能性が高い。後続行だけにcloserがある候補へ絞ると、1行目だけで戻る候補をparse前に除ける。
        if self
            .exit_evidence(&lines[0], line_with_newline, region)
            .is_some()
        {
            return None;
        }
        last_occurrences.iter().copied().find(|&index| {
            self.exit_evidence(&lines[index], line_with_newline, region)
                .is_some()
        })
    }
}

fn is_unclosed_comment_leader_prefix(lines: &[String]) -> bool {
    is_star_comment_prefix(lines) && lines.iter().all(|line| line.trim_start() != "*/")
}

fn is_star_comment_prefix(lines: &[String]) -> bool {
    lines.len() >= 2
        && lines.iter().all(|line| {
            let trimmed = line.trim_start();
            trimmed == "*" || trimmed == "*/" || trimmed.starts_with("* ")
        })
}

fn strongest_pattern_evidence(
    patterns: &[SyntaxRegex],
    line_with_newline: &str,
    region: &mut SyntaxRegion,
) -> Option<ExitEvidence> {
    let mut strongest = None;
    for pattern in patterns {
        if pattern.search(line_with_newline, 0, line_with_newline.len(), Some(region))
            && let Some((start, end)) = region.pos(0)
        {
            let evidence = ExitEvidence {
                start,
                consumed: end.saturating_sub(start),
            };
            if strongest.is_none_or(|current| evidence.strength_cmp(current) == Ordering::Greater) {
                strongest = Some(evidence);
            }
        }
    }
    strongest
}

fn exit_is_partial_comment_delimiter(line: &str, evidence: ExitEvidence) -> bool {
    let Some(end) = evidence.start.checked_add(evidence.consumed) else {
        return true;
    };
    line.get(evidence.start..end) == Some("/")
        && (line
            .get(end..)
            .is_some_and(|suffix| suffix.starts_with('/'))
            || line
                .get(..evidence.start)
                .is_some_and(|prefix| prefix.ends_with('*')))
}

impl SyntaxEngine {
    #[cfg(test)]
    pub(crate) fn new() -> Result<Self, HighlightError> {
        Self::for_input(false)
    }

    pub(crate) fn for_input(ascii: bool) -> Result<Self, HighlightError> {
        type SyntaxBundle = (SyntaxSet, Vec<String>);
        static ASCII: OnceLock<Result<SyntaxBundle, HighlightError>> = OnceLock::new();
        static UNICODE: OnceLock<Result<SyntaxBundle, HighlightError>> = OnceLock::new();
        let (cell, data): (_, &[u8]) = if ascii {
            (
                &ASCII,
                include_bytes!(concat!(env!("OUT_DIR"), "/syntax-ascii.packdump")),
            )
        } else {
            (
                &UNICODE,
                include_bytes!(concat!(env!("OUT_DIR"), "/syntax.packdump")),
            )
        };
        let (syntaxes, subset) = cell
            .get_or_init(|| {
                let (syntaxes, subset): SyntaxBundle = syntect::dumps::from_uncompressed_data(data)
                    .map_err(|error| HighlightError::Syntect(error.to_string()))?;
                if syntaxes.find_syntax_by_name("Plain Text").is_none() {
                    return Err(HighlightError::MissingPlainText);
                }
                Ok((syntaxes, subset))
            })
            .as_ref()
            .map_err(Clone::clone)?;
        static ASSETS: OnceLock<Result<SyntaxAssets, HighlightError>> = OnceLock::new();
        let assets = ASSETS
            .get_or_init(|| {
                let (themes, continuation_candidates): SyntaxMetadata =
                    syntect::dumps::from_uncompressed_data(include_bytes!(concat!(
                        env!("OUT_DIR"),
                        "/syntax-metadata.packdump"
                    )))
                    .map_err(|error| HighlightError::Syntect(error.to_string()))?;
                let opaque_scope_prefixes = [
                    Scope::new("comment")
                        .map_err(|error| HighlightError::Syntect(error.to_string()))?,
                    Scope::new("string")
                        .map_err(|error| HighlightError::Syntect(error.to_string()))?,
                ];
                Ok(SyntaxAssets {
                    themes,
                    continuation_candidates,
                    opaque_scope_prefixes,
                })
            })
            .as_ref()
            .map_err(Clone::clone)?;
        Ok(Self {
            syntaxes,
            subset,
            assets,
        })
    }

    /// 軽量版にも全言語の拡張子と shebang がある。選ばれた文法の本体がない時だけ
    /// 完全版を読み、必ず同じ bundle の SyntaxReference と SyntaxSet を対にして返す。
    fn resolve(
        &self,
        path: Option<&str>,
        first_line: Option<&str>,
    ) -> Result<Option<(Self, &'static SyntaxReference)>, HighlightError> {
        let Some(syntax) = detect_syntax(self.syntaxes, path, first_line) else {
            return Ok(None);
        };
        if self.subset.is_empty() || self.subset.contains(&syntax.name) {
            return Ok(Some((*self, syntax)));
        }
        let full = Self::for_input(false)?;
        Ok(detect_syntax(full.syntaxes, path, first_line).map(|s| (full, s)))
    }

    pub(crate) fn session<'engine>(
        &'engine self,
        path: Option<&str>,
        first_line: Option<&str>,
        theme_choice: ThemeChoice,
    ) -> Result<Option<SyntaxSession<'engine>>, HighlightError> {
        self.session_with_state_lease(path, first_line, theme_choice, None)
    }

    pub(crate) fn session_with_budget<'engine>(
        &'engine self,
        path: Option<&str>,
        first_line: Option<&str>,
        theme_choice: ThemeChoice,
        ledger: &DerivedMemoryLedger,
    ) -> Result<Option<SyntaxSession<'engine>>, HighlightError> {
        let lease = ledger
            .reserve(
                DerivedMemoryPool::DecorationWorkspace,
                SYNTAX_STATE_BASE_BYTES,
            )
            .map_err(|_| HighlightError::WorkspaceBudgetExceeded)?;
        self.session_with_state_lease(path, first_line, theme_choice, Some(lease))
    }

    fn session_with_state_lease<'engine>(
        &'engine self,
        path: Option<&str>,
        first_line: Option<&str>,
        theme_choice: ThemeChoice,
        state_lease: Option<DerivedMemoryLease>,
    ) -> Result<Option<SyntaxSession<'engine>>, HighlightError> {
        let Some((engine, syntax)) = self.resolve(path, first_line)? else {
            return Ok(None);
        };
        let highlighter = engine.highlighter(theme_choice)?;
        Ok(Some(SyntaxSession::new(
            engine.syntaxes,
            syntax,
            highlighter,
            state_lease,
        )))
    }

    /// Hunk先頭から読めるsource lineだけを使い、欠けたprefixで継続中だったgrammar contextを選ぶ。
    ///
    /// 候補は改行後も残り、prefix内で通常stateへ合流するcontextに限る。終了regexが消費する
    /// delimiter長、合流位置の順で候補を絞る。`* `prefixでは`/**`に対するopener regexの
    /// 消費長も使い、JSDocと通常block commentを区別する。同じ強さの候補が異なるspanを返す場合は
    /// 入力だけでは一意に決められないため、通常stateのsessionを返す。Baseline grammarがexit位置を
    /// commentまたはstring scopeとして読む場合、その文字列は外側contextのcloserに数えない。
    /// Closerがない`* `prefixも、grammarのblock-comment候補のうち同じ基準で最も具体的な候補を採用する。
    pub(crate) fn session_with_inferred_continuation<'engine>(
        &'engine self,
        path: Option<&str>,
        first_line: Option<&str>,
        theme_choice: ThemeChoice,
        lines: &[String],
        ledger: &DerivedMemoryLedger,
    ) -> Result<Option<SyntaxSession<'engine>>, HighlightError> {
        let Some((engine, syntax)) = self.resolve(path, first_line)? else {
            return Ok(None);
        };
        let highlighter = engine.highlighter(theme_choice)?;
        let mut replay = None;
        let marker =
            engine.infer_continuation_marker(syntax, highlighter, lines, ledger, &mut replay);
        if marker.is_some() || replay.as_ref().is_some_and(|probe| probe.lines.len() == 0) {
            replay = None;
        }
        let lease = ledger
            .reserve(
                DerivedMemoryPool::DecorationWorkspace,
                SYNTAX_STATE_BASE_BYTES,
            )
            .map_err(|_| HighlightError::WorkspaceBudgetExceeded)?;
        let mut session = SyntaxSession::new(engine.syntaxes, syntax, highlighter, Some(lease));
        session.replay = replay;
        if let Some(marker) = marker {
            let seeded = session.highlight_line_with_budget(&marker, ledger, None)?;
            if seeded.is_none() {
                session.reset_after_skipped_line();
            }
        }
        Ok(Some(session))
    }

    fn highlighter(
        &self,
        choice: ThemeChoice,
    ) -> Result<&'static Highlighter<'static>, HighlightError> {
        static DARK: OnceLock<Highlighter<'static>> = OnceLock::new();
        static LIGHT: OnceLock<Highlighter<'static>> = OnceLock::new();
        let (name, cell) = match choice {
            ThemeChoice::Dark => ("base16-ocean.dark", &DARK),
            ThemeChoice::Light => ("InspiredGitHub", &LIGHT),
        };
        let theme = self
            .assets
            .themes
            .themes
            .get(name)
            .ok_or(HighlightError::MissingTheme(name))?;
        Ok(cell.get_or_init(|| Highlighter::new(theme)))
    }

    fn infer_continuation_marker(
        &self,
        syntax: &SyntaxReference,
        highlighter: &Highlighter<'_>,
        lines: &[String],
        ledger: &DerivedMemoryLedger,
        replay: &mut Option<SyntaxReplay>,
    ) -> Option<String> {
        let candidates = self.assets.continuation_candidates.get(&syntax.scope)?;
        let filter_line_bytes = lines
            .iter()
            .map(String::len)
            .max()
            .unwrap_or(0)
            .max(3)
            .checked_add(1)?;
        let _filter_line_lease = ledger
            .reserve(DerivedMemoryPool::DecorationWorkspace, filter_line_bytes)
            .ok()?;
        let candidate_entry_bytes =
            size_of::<(&ContinuationCandidate, usize)>().checked_add(size_of::<&str>())?;
        // `SyntaxRegion::new`はOnigurumaのcapture 8個分を確保する。候補Vec 2本と合わせて
        // request固有allocationを生成前にDecorationWorkspaceへ計上する。
        let exit_region_bytes = size_of::<SyntaxRegion>()
            .checked_add(8_usize.checked_mul(2)?.checked_mul(size_of::<i32>())?)?;
        let candidate_workspace_bytes = candidates
            .len()
            .checked_mul(candidate_entry_bytes)?
            .checked_add(exit_region_bytes)?;
        let _candidate_workspace_lease = ledger
            .reserve(
                DerivedMemoryPool::DecorationWorkspace,
                candidate_workspace_bytes,
            )
            .ok()?;
        let mut filter_line = String::with_capacity(filter_line_bytes);
        let mut exit_region = SyntaxRegion::new();
        // 終了パターンは行単位なので、同じ文字列は最後の位置だけを調べればよい。
        // 先頭行に一致する候補は除外するため、先頭と同じ行は後続の根拠にならない。
        let mut indices = [0; MAX_CONTINUATION_INFERENCE_LINES];
        let mut count = 0;
        for index in (1..lines.len()).rev() {
            let line = &lines[index];
            if line != &lines[0] && !lines[index + 1..].contains(line) {
                indices[count] = index;
                count += 1;
            }
        }
        let mut eligible_candidates = Vec::with_capacity(candidates.len());
        eligible_candidates.extend(candidates.iter().filter_map(|candidate| {
            candidate
                .last_exit_line(lines, &indices[..count], &mut filter_line, &mut exit_region)
                .map(|last_exit| (candidate, last_exit))
        }));
        let mut best_score = None;
        let mut best_visible_score = None;
        let mut selected_markers = Vec::with_capacity(candidates.len());
        let star_comment_prefix = is_star_comment_prefix(lines);
        let unclosed_comment_fallback = is_unclosed_comment_leader_prefix(lines);
        if eligible_candidates.is_empty() && !unclosed_comment_fallback {
            return None;
        }

        let max_probe_line = if unclosed_comment_fallback {
            lines.len().checked_sub(1)?
        } else {
            eligible_candidates
                .iter()
                .map(|(_, last_exit)| *last_exit)
                .max()?
        };
        let probe_lines = &lines[..=max_probe_line];
        let (baseline_seed, probe) = self.probe_baseline(syntax, probe_lines, ledger)?;
        let baseline_states = &replay.insert(probe).states;

        if unclosed_comment_fallback {
            let mut best_opener_consumed = None;
            for candidate in candidates {
                if !candidate.is_block_comment(&mut filter_line, &mut exit_region)
                    || candidate.has_visible_opener(lines, &mut filter_line)
                {
                    continue;
                }
                let mut inferred = self.probe_session(syntax, ledger)?;
                inferred
                    .advance_with_budget(&candidate.marker, ledger)
                    .ok()??;
                if inferred.same_state(&baseline_seed) {
                    continue;
                }
                let mut converged = false;
                for (line_index, line) in lines.iter().enumerate() {
                    inferred.advance_with_budget(line, ledger).ok()??;
                    if inferred.same_state(&baseline_states[line_index]) {
                        converged = true;
                        break;
                    }
                }
                if !converged {
                    let opener_consumed = candidate
                        .opener_evidence("/**", &mut filter_line, &mut exit_region)
                        .map_or(0, |evidence| evidence.consumed);
                    match best_opener_consumed.map(|current| opener_consumed.cmp(&current)) {
                        Some(Ordering::Less) => {}
                        Some(Ordering::Equal) => {
                            selected_markers.push(candidate.marker.as_str());
                        }
                        Some(Ordering::Greater) | None => {
                            best_opener_consumed = Some(opener_consumed);
                            selected_markers.clear();
                            selected_markers.push(candidate.marker.as_str());
                        }
                    }
                }
            }
            if !selected_markers.is_empty() {
                return self.equivalent_inference_marker(
                    syntax,
                    highlighter,
                    &selected_markers,
                    lines,
                    ledger,
                );
            }
        }

        for (candidate, last_exit) in &eligible_candidates {
            let mut inferred = self.probe_session(syntax, ledger)?;
            inferred
                .advance_with_budget(&candidate.marker, ledger)
                .ok()??;
            if inferred.same_state(&baseline_seed) {
                continue;
            }

            let mut convergence_line = None;
            for (line_index, line) in lines[..=*last_exit].iter().enumerate() {
                inferred.advance_with_budget(line, ledger).ok()??;
                if inferred.same_state(&baseline_states[line_index]) {
                    convergence_line = Some(line_index);
                    break;
                }
            }
            let Some(convergence_line) = convergence_line else {
                continue;
            };
            // 先頭行だけで戻るcontextは引数・型・groupなどにも多く、欠けたprefixの証拠にならない。
            // 2行以上を同じstateで説明できる候補だけに絞り、通常コードの誤着色を避ける。
            if convergence_line == 0 {
                continue;
            }
            let Some(exit_evidence) = candidate.exit_evidence(
                &lines[convergence_line],
                &mut filter_line,
                &mut exit_region,
            ) else {
                continue;
            };
            // `/`単独のexitが`//`や`*/`の一部に一致した場合、そのdelimiterは別contextが所有する。
            // regex literal候補などを採用すると、delimiterより前の通常コードを誤って継続扱いする。
            if exit_is_partial_comment_delimiter(&lines[convergence_line], exit_evidence) {
                continue;
            }
            let baseline_before_exit = convergence_line
                .checked_sub(1)
                .map_or(&baseline_seed, |index| &baseline_states[index]);
            let mut baseline_at_exit = self.probe_session_from_state(
                baseline_before_exit,
                lines[convergence_line].len(),
                ledger,
            )?;
            // Raw exit regexより先にbaseline grammarを適用する。`// ... */`や文字列内のquoteなど、
            // visibleな字句contextが所有するdelimiterは欠けた外側contextのcloserに数えない。
            if baseline_at_exit
                .scope_has_prefix_at_offset(
                    &lines[convergence_line],
                    exit_evidence.start,
                    &self.assets.opaque_scope_prefixes,
                    ledger,
                )
                .ok()??
            {
                continue;
            }
            let score = ContinuationScore {
                convergence_line,
                exit: exit_evidence,
                opener_consumed: if star_comment_prefix {
                    candidate
                        .opener_evidence("/**", &mut filter_line, &mut exit_region)
                        .map_or(0, |evidence| evidence.consumed)
                } else {
                    0
                },
            };
            // 候補と同じcontextを開くvisible openerがあれば、そのopenerだけでcloserを説明できる。
            // 同じか弱い終了証拠へfallbackすると別contextで前半を誤着色するため、scoreも保持する。
            if candidate.has_visible_opener(&lines[..=convergence_line], &mut filter_line) {
                if best_visible_score
                    .is_none_or(|current| score.strength_cmp(current) == Ordering::Greater)
                {
                    best_visible_score = Some(score);
                }
                continue;
            }
            match best_score.map(|current| score.strength_cmp(current)) {
                Some(Ordering::Less) => {}
                Some(Ordering::Equal) => {
                    selected_markers.push(candidate.marker.as_str());
                }
                Some(Ordering::Greater) | None => {
                    best_score = Some(score);
                    selected_markers.clear();
                    selected_markers.push(candidate.marker.as_str());
                }
            }
        }

        let best_score = best_score?;
        if best_visible_score
            .is_some_and(|visible| visible.strength_cmp(best_score) != Ordering::Less)
        {
            return None;
        }
        let convergence_line = best_score.convergence_line;
        self.equivalent_inference_marker(
            syntax,
            highlighter,
            &selected_markers,
            &lines[..=convergence_line],
            ledger,
        )
    }

    fn equivalent_inference_marker(
        &self,
        syntax: &SyntaxReference,
        highlighter: &Highlighter<'_>,
        markers: &[&str],
        lines: &[String],
        ledger: &DerivedMemoryLedger,
    ) -> Option<String> {
        let first_marker = *markers.first()?;
        if markers.len() == 1 {
            return Some(first_marker.to_owned());
        }

        let output_vec_bytes = lines
            .len()
            .checked_mul(size_of::<BudgetedHighlightedLine>())?
            .checked_mul(2)?;
        let _output_vec_lease = ledger
            .reserve(DerivedMemoryPool::DecorationWorkspace, output_vec_bytes)
            .ok()?;
        let expected =
            self.inference_highlight_output(syntax, highlighter, first_marker, lines, ledger)?;
        for marker in markers.iter().copied().skip(1) {
            let actual =
                self.inference_highlight_output(syntax, highlighter, marker, lines, ledger)?;
            if actual.len() != expected.len()
                || actual.iter().zip(&expected).any(|(actual, expected)| {
                    !syntax_spans_equivalent(&actual.spans, &expected.spans)
                })
            {
                return None;
            }
        }
        Some(first_marker.to_owned())
    }

    fn probe_baseline(
        &self,
        syntax: &SyntaxReference,
        probe_lines: &[String],
        ledger: &DerivedMemoryLedger,
    ) -> Option<(SyntaxProbeState, SyntaxReplay)> {
        let max_line_bytes = probe_lines.iter().map(String::len).max().unwrap_or(0);
        let state_bytes = SYNTAX_STATE_BASE_BYTES
            .checked_add(
                max_line_bytes.checked_mul(SyntaxProbeSession::STATE_BYTES_PER_INPUT_BYTE)?,
            )?
            .checked_mul(probe_lines.len().checked_add(1)?)?
            .checked_add(
                probe_lines
                    .len()
                    .checked_mul(size_of::<SyntaxProbeState>())?,
            )?;
        let pool = DerivedMemoryPool::DecorationWorkspace;
        let mut lease = ledger.reserve(pool, state_bytes).ok()?;
        // 先読みの複製は任意。もう片側の候補判定と本計算の一時領域を優先する。
        const MAX_REPLAY_STATES: usize = 3 * 1024 * 1024;
        const MAX_REPLAY_OPERATIONS: usize = 256 * 1024;
        let keep_lines = probe_lines.len() > 1
            && state_bytes <= MAX_REPLAY_STATES
            && ledger.snapshot().reserved_bytes(pool) < pool.limit_bytes() / 3
            && lease
                .reserve(MAX_REPLAY_OPERATIONS + probe_lines.len() * size_of::<ParsedLine>())
                .is_ok();
        let mut remaining = if keep_lines { MAX_REPLAY_OPERATIONS } else { 0 };
        let mut parsed = Vec::with_capacity(if keep_lines { probe_lines.len() } else { 0 });
        let (baseline_seed, states) = {
            let mut baseline = self.probe_session(syntax, ledger)?;
            baseline.advance_with_budget("", ledger).ok()??;
            let seed = baseline.snapshot();
            let mut states = Vec::with_capacity(probe_lines.len());
            for line in probe_lines {
                baseline
                    .advance_through(line, usize::MAX, ledger, |input| {
                        let bytes = input.text.capacity()
                            + input.operations.capacity() * size_of::<(usize, ScopeStackOp)>();
                        if bytes <= remaining {
                            remaining -= bytes;
                            parsed.push(input);
                        } else {
                            remaining = 0;
                        }
                    })
                    .ok()??;
                states.push(baseline.snapshot());
            }
            (seed, states)
        };
        Some((
            baseline_seed,
            SyntaxReplay {
                states,
                lines: parsed.into_iter().enumerate(),
                _lease: lease,
            },
        ))
    }

    fn probe_session<'engine>(
        &'engine self,
        syntax: &'engine SyntaxReference,
        ledger: &DerivedMemoryLedger,
    ) -> Option<SyntaxProbeSession<'engine>> {
        let lease = ledger
            .reserve(
                DerivedMemoryPool::DecorationWorkspace,
                SYNTAX_STATE_BASE_BYTES,
            )
            .ok()?;
        Some(SyntaxProbeSession::new(self.syntaxes, syntax, lease))
    }

    fn probe_session_from_state<'engine>(
        &'engine self,
        state: &SyntaxProbeState,
        line_len: usize,
        ledger: &DerivedMemoryLedger,
    ) -> Option<SyntaxProbeSession<'engine>> {
        let state_bytes = line_len
            .checked_mul(SyntaxProbeSession::STATE_BYTES_PER_INPUT_BYTE)?
            .checked_add(SYNTAX_STATE_BASE_BYTES)?;
        let lease = ledger
            .reserve(DerivedMemoryPool::DecorationWorkspace, state_bytes)
            .ok()?;
        Some(SyntaxProbeSession::from_state(self.syntaxes, state, lease))
    }

    fn inference_highlight_output<'engine>(
        &'engine self,
        syntax: &'engine SyntaxReference,
        highlighter: &Highlighter<'_>,
        marker: &str,
        lines: &[String],
        ledger: &DerivedMemoryLedger,
    ) -> Option<Vec<BudgetedHighlightedLine>> {
        let lease = ledger
            .reserve(
                DerivedMemoryPool::DecorationWorkspace,
                SYNTAX_STATE_BASE_BYTES,
            )
            .ok()?;
        let mut session = SyntaxSession::new(self.syntaxes, syntax, highlighter, Some(lease));
        drop(
            session
                .highlight_line_with_budget(marker, ledger, None)
                .ok()??,
        );
        lines
            .iter()
            .map(|line| {
                session
                    .highlight_line_with_budget(line, ledger, None)
                    .ok()?
            })
            .collect()
    }

    fn highlight(&self, request: &SyntaxRequest) -> Result<Vec<HighlightedLine>, HighlightError> {
        let mut session = self.session(
            request.path.as_deref(),
            request.first_line.as_deref(),
            request.theme,
        )?;
        let mut output = Vec::with_capacity(request.lines.len());
        let mut cache = SyntaxCache::new(&DerivedMemoryLedger::new());

        for line in request.lines.iter() {
            output.push(match session.as_mut() {
                Some(session) => session.highlight_line_inner(line, cache.as_mut())?,
                None => HighlightedLine::Plain,
            });
        }
        Ok(output)
    }
}

/// 1 file side・1 hunk の連続したparse state。
///
/// Decoration計算はold/new用に2つ作り、deletionはoldだけ、additionはnewだけ、contextは両方へ
/// 順番どおり渡す。Hunkごとに作り直すことで、別hunkの不完全なsyntax stateを持ち越さない。
pub(crate) struct SyntaxSession<'engine> {
    syntaxes: &'engine SyntaxSet,
    syntax: &'engine SyntaxReference,
    highlighter: &'engine Highlighter<'engine>,
    state: Rc<SyntaxState>,
    replay: Option<SyntaxReplay>,
    state_input_bytes: usize,
    state_lease: Option<DerivedMemoryLease>,
}

#[derive(Clone, PartialEq, Eq)]
struct SyntaxState {
    parse: ParseState,
    highlight: HighlightState,
}

impl SyntaxState {
    fn new(syntax: &SyntaxReference, highlighter: &Highlighter<'_>) -> Self {
        Self {
            parse: ParseState::new(syntax),
            highlight: HighlightState::new(highlighter, ScopeStack::new()),
        }
    }
}

/// 同じ hunk の両側で、入力と遷移前の状態が完全に一致した行だけを再利用する。
/// 複数行の文字列やコメントでは同じ行でも異なる色・遷移先になる。
pub(crate) struct SyntaxCache<'engine> {
    entries: VecDeque<SyntaxTransition<'engine>>,
    _lease: DerivedMemoryLease,
}

struct SyntaxTransition<'engine> {
    syntax: &'engine SyntaxReference,
    highlighter: &'engine Highlighter<'engine>,
    line: Box<str>,
    before: Rc<SyntaxState>,
    after: Rc<SyntaxState>,
    state_input_bytes: usize,
    spans: SyntaxSpans,
    offset: usize,
}

/// Oniguruma の capture を含む状態をスレッド間で共有せず、同じ文法・配色と
/// 直前の入力から各区間の開始状態を再現する。再現結果は必ず元の状態と比較する。
#[derive(Clone, Copy)]
pub(crate) struct SyntaxSeed<'a> {
    syntaxes: &'a SyntaxSet,
    syntax: &'a SyntaxReference,
    highlighter: &'a Highlighter<'a>,
    line: &'a str,
}

impl<'a> SyntaxSeed<'a> {
    pub(crate) fn reproduce(self, ledger: &DerivedMemoryLedger) -> Option<SyntaxSession<'a>> {
        let lease = ledger
            .reserve(
                DerivedMemoryPool::DecorationWorkspace,
                SYNTAX_STATE_BASE_BYTES,
            )
            .ok()?;
        let mut session =
            SyntaxSession::new(self.syntaxes, self.syntax, self.highlighter, Some(lease));
        session
            .highlight_line_with_budget(self.line, ledger, None)
            .ok()??;
        Some(session)
    }

    pub(crate) fn matches(self, active: &SyntaxSession<'_>, ledger: &DerivedMemoryLedger) -> bool {
        self.reproduce(ledger)
            .is_some_and(|session| session.state == active.state)
    }
}

impl SyntaxCache<'_> {
    const SLOTS: usize = 16;
    const MAX_LINE: usize = 2048;
    const MAX_STATE_INPUT: usize = 8192;

    pub(crate) fn new(ledger: &DerivedMemoryLedger) -> Option<Self> {
        let pool = DerivedMemoryPool::DecorationWorkspace;
        let state_bytes = SYNTAX_STATE_BASE_BYTES
            + size_of::<SyntaxState>()
            + 2 * size_of::<usize>()
            + Self::MAX_STATE_INPUT * SyntaxSession::STATE_BYTES_PER_INPUT_BYTE;
        let entry_bytes = size_of::<SyntaxTransition<'_>>()
            + 2 * state_bytes
            + SyntaxSpans::SHARED_OVERHEAD
            + Self::MAX_LINE * (1 + size_of::<SyntaxSpan>());
        // 片側の先読みが残っていても、もう片側の解析を任意のキャッシュで妨げない。
        // 並列時は親の全容量でなく、各区間に残っている作業枠を基準にする。
        if ledger.snapshot().reserved_bytes(pool) > pool.limit_bytes() / 2 {
            return None;
        }
        let slots = Self::SLOTS.min(ledger.workspace_available() / 2 / entry_bytes);
        if slots == 0 {
            return None;
        }
        let lease = ledger.reserve(pool, slots * entry_bytes).ok()?;
        Some(Self {
            entries: VecDeque::with_capacity(slots),
            _lease: lease,
        })
    }
}

/// 候補stateの合流判定だけを行い、theme lookupと`SyntaxSpan`生成を持たないparse session。
struct SyntaxProbeSession<'engine> {
    syntaxes: &'engine SyntaxSet,
    parse_state: ParseState,
    scope_stack: ScopeStack,
    state_lease: DerivedMemoryLease,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SyntaxProbeState {
    parse_state: ParseState,
    scope_stack: ScopeStack,
}

struct ParsedLine {
    text: String,
    operations: Vec<(usize, ScopeStackOp)>,
}

impl ParsedLine {
    fn parse(
        line: &str,
        state: &mut ParseState,
        syntaxes: &SyntaxSet,
    ) -> Result<Self, HighlightError> {
        // `load_defaults_newlines` のgrammarはline末尾の`\n`でsingle-line contextをpopする。
        // Modelは改行をlogical lineから分離するため、worker内だけsynthetic newlineを補い、返す
        // spanはoriginal byte lengthでclipする。
        let mut text = String::with_capacity(line.len() + 1);
        text.push_str(line);
        text.push('\n');
        let operations = state
            .parse_line(&text, syntaxes)
            .map_err(|error| HighlightError::Syntect(error.to_string()))?;
        Ok(Self { text, operations })
    }
}

/// 継続候補の判定では先頭に空行を補うため、実際の先頭行とは parser の状態が違う。
/// 直前の状態が合流してからだけ操作列を使い、配色は実際の scope stack から計算する。
struct SyntaxReplay {
    states: Vec<SyntaxProbeState>,
    lines: std::iter::Enumerate<std::vec::IntoIter<ParsedLine>>,
    _lease: DerivedMemoryLease,
}

impl SyntaxReplay {
    fn next(&mut self, line: &str, state: &ParseState) -> Option<(ParsedLine, ParseState)> {
        let (index, input) = self.lines.next()?;
        if index == 0
            || input.text.strip_suffix('\n') != Some(line)
            || self.states[index - 1].parse_state != *state
        {
            return None;
        }
        Some((input, self.states[index].parse_state.clone()))
    }
}

impl<'engine> SyntaxSession<'engine> {
    const STATE_BYTES_PER_INPUT_BYTE: usize = 8;

    fn new(
        syntaxes: &'engine SyntaxSet,
        syntax: &'engine SyntaxReference,
        highlighter: &'engine Highlighter<'engine>,
        state_lease: Option<DerivedMemoryLease>,
    ) -> Self {
        Self {
            syntaxes,
            syntax,
            highlighter,
            state: Rc::new(SyntaxState::new(syntax, highlighter)),
            replay: None,
            state_input_bytes: 0,
            state_lease,
        }
    }

    /// Logical lineのtransient working setを事前leaseし、output capacity leaseを返す。
    ///
    /// `Ok(None)`はworkspace不足。Lineをparseせずstateをresetするため、callerはそのlineだけPlainとして
    /// 扱い、後続lineを未知stateから継続しない。
    pub(crate) fn highlight_line_with_budget(
        &mut self,
        line: &str,
        ledger: &DerivedMemoryLedger,
        cache: Option<&mut SyntaxCache<'engine>>,
    ) -> Result<Option<BudgetedHighlightedLine>, HighlightError> {
        if line.len() > MAX_SYNTAX_LINE_BYTES || !self.ensure_state_budget(line.len()) {
            self.reset_after_skipped_line();
            return Ok(None);
        }
        let Some(workspace_bytes) = syntax_workspace_upper_bound(line.len()) else {
            self.reset_after_skipped_line();
            return Ok(None);
        };
        let mut workspace =
            match ledger.reserve(DerivedMemoryPool::DecorationWorkspace, workspace_bytes) {
                Ok(lease) => lease,
                Err(_) => {
                    self.reset_after_skipped_line();
                    return Ok(None);
                }
            };
        let spans = self.styled_line(line, cache, 1)?;
        let output_bytes = spans
            .capacity()
            .checked_mul(size_of::<SyntaxSpan>())
            .unwrap_or(workspace_bytes);
        if output_bytes > workspace.bytes() {
            // Upper-bound違反を事後chargeすると、allocation済みの未計上期間が生じる。Payloadをlease
            // より先にdropし、このlineをpublishしない。
            drop(spans);
            return Ok(None);
        } else {
            let released = workspace.bytes() - output_bytes;
            if workspace.release(released).is_err() {
                return Ok(None);
            }
        }
        Ok(Some(BudgetedHighlightedLine {
            spans,
            lease: (output_bytes > 0).then_some(workspace),
        }))
    }

    /// Logical source lineを1行進め、original content byteへのspanを返す。
    #[cfg(test)]
    pub(crate) fn highlight_line(&mut self, line: &str) -> Result<HighlightedLine, HighlightError> {
        self.highlight_line_inner(line, None)
    }

    fn highlight_line_inner(
        &mut self,
        line: &str,
        cache: Option<&mut SyntaxCache<'engine>>,
    ) -> Result<HighlightedLine, HighlightError> {
        if line.len() > MAX_SYNTAX_LINE_BYTES {
            self.reset_after_skipped_line();
            return Ok(HighlightedLine::Plain);
        }
        Ok(HighlightedLine::Styled(
            match self.styled_line(line, cache, 0)? {
                SyntaxSpans::Owned(spans) => spans,
                SyntaxSpans::Shared(entry) => {
                    let mut owned = Vec::with_capacity(entry.capacity);
                    owned.extend_from_slice(&entry.spans);
                    owned
                }
            },
        ))
    }

    pub(crate) fn same_state(&self, other: &Self) -> bool {
        std::ptr::eq(self.syntax, other.syntax)
            && std::ptr::eq(self.highlighter, other.highlighter)
            && self.state == other.state
    }

    /// 異なる行が続いても状態が動かない区間だけを並列候補にする。これは負荷の
    /// 見積もりであり、後続区間にも同じ状態が続くかは各境界で別途検証する。
    pub(crate) fn repeated_state<'a>(
        &'a self,
        cache: &'a SyntaxCache<'_>,
        ledger: &DerivedMemoryLedger,
    ) -> Option<SyntaxSeed<'a>> {
        if cache.entries.len() != SyntaxCache::SLOTS
            || cache
                .entries
                .iter()
                .any(|entry| !Rc::ptr_eq(&entry.before, &entry.after) || self.state != entry.before)
        {
            return None;
        }
        self.seed(&cache.entries.back()?.line, ledger)
    }

    pub(crate) fn seed<'a>(
        &'a self,
        line: &'a str,
        ledger: &DerivedMemoryLedger,
    ) -> Option<SyntaxSeed<'a>> {
        let seed = SyntaxSeed {
            syntaxes: self.syntaxes,
            syntax: self.syntax,
            highlighter: self.highlighter,
            line,
        };
        seed.matches(self, ledger).then_some(seed)
    }

    fn styled_line(
        &mut self,
        line: &str,
        cache: Option<&mut SyntaxCache<'engine>>,
        offset: usize,
    ) -> Result<SyntaxSpans, HighlightError> {
        let probed = self
            .replay
            .as_mut()
            .and_then(|replay| replay.next(line, &self.state.parse));
        if self
            .replay
            .as_ref()
            .is_some_and(|probe| probe.lines.len() == 0)
        {
            self.replay = None;
        }
        let next_bytes = self.state_input_bytes.saturating_add(line.len() + 1);
        let Some(cache) = cache.filter(|_| line.len() <= SyntaxCache::MAX_LINE) else {
            self.state_input_bytes = next_bytes;
            return self.parse_line(line, offset, probed);
        };
        // Plain Text には本文を読む規則がないことを build 時に検証している。
        let plain = self.syntax.name == "Plain Text";
        if let Some(entry) = cache.entries.iter().rev().find(|entry| {
            entry.line.len() == line.len()
                && (plain || entry.line.as_ref() == line)
                && entry.offset == offset
                && std::ptr::eq(entry.syntax, self.syntax)
                && std::ptr::eq(entry.highlighter, self.highlighter)
                && entry.before == self.state
        }) {
            self.state = Rc::clone(&entry.after);
            self.state_input_bytes = entry.state_input_bytes;
            return Ok(entry.spans.clone());
        }

        // 深いネストや逆参照用の入力を抱えた状態を無制限に複製しない。
        if next_bytes > SyntaxCache::MAX_STATE_INPUT {
            self.state_input_bytes = next_bytes;
            return self.parse_line(line, offset, probed);
        }
        if cache.entries.len() == cache.entries.capacity() {
            cache.entries.pop_front();
        }
        let before = Rc::clone(&self.state);
        let spans = self.parse_line(line, offset, probed)?;
        if spans.capacity() > SyntaxCache::MAX_LINE {
            self.state_input_bytes = next_bytes;
            return Ok(spans);
        }
        let spans = spans.into_shared();
        // 閉じ括弧などで既知の状態へ戻ると抜けたブロックの入力は残らない。
        // 同じ状態の実体を再利用し、複製上限もその時点の入力長に戻す。
        if before == self.state {
            self.state = Rc::clone(&before);
        } else if let Some(previous) = cache.entries.iter().rev().find(|entry| {
            std::ptr::eq(entry.syntax, self.syntax)
                && std::ptr::eq(entry.highlighter, self.highlighter)
                && entry.after == self.state
        }) {
            self.state = Rc::clone(&previous.after);
            self.state_input_bytes = previous.state_input_bytes;
        } else {
            self.state_input_bytes = next_bytes;
        }
        cache.entries.push_back(SyntaxTransition {
            syntax: self.syntax,
            highlighter: self.highlighter,
            line: line.into(),
            before,
            after: Rc::clone(&self.state),
            state_input_bytes: self.state_input_bytes,
            spans: spans.clone(),
            offset,
        });
        Ok(spans)
    }

    fn parse_line(
        &mut self,
        line: &str,
        origin: usize,
        probed: Option<(ParsedLine, ParseState)>,
    ) -> Result<SyntaxSpans, HighlightError> {
        let state = Rc::make_mut(&mut self.state);
        let input = if let Some((input, after)) = probed {
            state.parse = after;
            input
        } else {
            ParsedLine::parse(line, &mut state.parse, self.syntaxes)?
        };
        // synthetic newline を含む領域 Vec を span へ変換する。空行を含めてこの
        // capacity が result pool の課金と後続行の省略境界を決める。
        let regions: Vec<_> = HighlightIterator::new(
            &mut state.highlight,
            &input.operations,
            &input.text,
            self.highlighter,
        )
        .collect();
        let mut offset = 0_usize;
        let spans: Vec<_> = regions
            .into_iter()
            .filter_map(|(style, text)| {
                let start = offset;
                offset += text.len();
                let end = offset.min(line.len());
                (start < end).then_some(SyntaxSpan {
                    byte_range: origin + start..origin + end,
                    foreground: (style.foreground.r, style.foreground.g, style.foreground.b),
                    bold: style.font_style.contains(FontStyle::BOLD),
                    italic: style.font_style.contains(FontStyle::ITALIC),
                    underline: style.font_style.contains(FontStyle::UNDERLINE),
                })
            })
            .collect();
        Ok(SyntaxSpans::Owned(spans))
    }

    fn ensure_state_budget(&mut self, line_len: usize) -> bool {
        let Some(lease) = self.state_lease.as_mut() else {
            return false;
        };
        let Some(required) = line_len
            .checked_mul(Self::STATE_BYTES_PER_INPUT_BYTE)
            .and_then(|bytes| bytes.checked_add(SYNTAX_STATE_BASE_BYTES))
        else {
            return false;
        };
        if required <= lease.bytes() {
            return true;
        }
        let additional = required - lease.bytes();
        lease.reserve(additional).is_ok()
    }

    /// Decodeまたはparseを省略したsource lineの後で、grammar stateをhunk先頭へ戻す。
    ///
    /// 省略したlineがmultiline string/commentを開閉したかは判定できない。直前stateを継続すると
    /// 未確認の遷移を既知として扱うため、callerは省略したlineが属するold/new sideだけをresetする。
    pub(crate) fn reset_after_skipped_line(&mut self) {
        self.replay = None;
        self.state = Rc::new(SyntaxState::new(self.syntax, self.highlighter));
        self.state_input_bytes = 0;
    }

    pub(crate) fn discard_replay(&mut self) {
        self.replay = None;
    }
}

impl<'engine> SyntaxProbeSession<'engine> {
    const STATE_BYTES_PER_INPUT_BYTE: usize = 8;

    fn new(
        syntaxes: &'engine SyntaxSet,
        syntax: &'engine SyntaxReference,
        state_lease: DerivedMemoryLease,
    ) -> Self {
        Self {
            syntaxes,
            parse_state: ParseState::new(syntax),
            scope_stack: ScopeStack::new(),
            state_lease,
        }
    }

    fn from_state(
        syntaxes: &'engine SyntaxSet,
        state: &SyntaxProbeState,
        state_lease: DerivedMemoryLease,
    ) -> Self {
        Self {
            syntaxes,
            parse_state: state.parse_state.clone(),
            scope_stack: state.scope_stack.clone(),
            state_lease,
        }
    }

    /// Snapshotの次のlineをparseし、`offset`の文字へ適用されるscopeを返す。
    ///
    /// Parser operationはそのbyteから始まるspanのscopeを変更するため、`offset`と同位置のoperationも
    /// 適用する。`None`はline上限、workspace不足、またはoffset範囲外で判定できなかったことを表す。
    fn scope_has_prefix_at_offset(
        &mut self,
        line: &str,
        offset: usize,
        prefixes: &[Scope],
        ledger: &DerivedMemoryLedger,
    ) -> Result<Option<bool>, HighlightError> {
        if offset > line.len()
            || self
                .advance_through(line, offset, ledger, |_| {})?
                .is_none()
        {
            return Ok(None);
        }
        Ok(Some(prefixes.iter().any(|prefix| {
            self.scope_stack
                .scopes
                .iter()
                .any(|scope| prefix.is_prefix_of(*scope))
        })))
    }

    fn advance_with_budget(
        &mut self,
        line: &str,
        ledger: &DerivedMemoryLedger,
    ) -> Result<Option<()>, HighlightError> {
        self.advance_through(line, usize::MAX, ledger, |_| {})
    }

    fn advance_through(
        &mut self,
        line: &str,
        offset: usize,
        ledger: &DerivedMemoryLedger,
        record: impl FnOnce(ParsedLine),
    ) -> Result<Option<()>, HighlightError> {
        if line.len() > MAX_SYNTAX_LINE_BYTES || !self.ensure_state_budget(line.len()) {
            return Ok(None);
        }
        let Some(workspace_bytes) = syntax_workspace_upper_bound(line.len()) else {
            return Ok(None);
        };
        let _workspace =
            match ledger.reserve(DerivedMemoryPool::DecorationWorkspace, workspace_bytes) {
                Ok(lease) => lease,
                Err(_) => return Ok(None),
            };
        let input = ParsedLine::parse(line, &mut self.parse_state, self.syntaxes)?;
        for (position, operation) in &input.operations {
            if *position > offset {
                break;
            }
            self.scope_stack
                .apply(operation)
                .map_err(|error| HighlightError::Syntect(error.to_string()))?;
        }
        record(input);
        Ok(Some(()))
    }

    fn snapshot(&self) -> SyntaxProbeState {
        SyntaxProbeState {
            parse_state: self.parse_state.clone(),
            scope_stack: self.scope_stack.clone(),
        }
    }

    fn same_state(&self, other: &SyntaxProbeState) -> bool {
        self.parse_state == other.parse_state && self.scope_stack == other.scope_stack
    }

    fn ensure_state_budget(&mut self, line_len: usize) -> bool {
        let Some(required) = line_len
            .checked_mul(Self::STATE_BYTES_PER_INPUT_BYTE)
            .and_then(|bytes| bytes.checked_add(SYNTAX_STATE_BASE_BYTES))
        else {
            return false;
        };
        if required <= self.state_lease.bytes() {
            return true;
        }
        self.state_lease
            .reserve(required - self.state_lease.bytes())
            .is_ok()
    }
}

pub(crate) fn syntax_spans_equivalent(left: &[SyntaxSpan], right: &[SyntaxSpan]) -> bool {
    if left.is_empty() || right.is_empty() {
        return left.is_empty() && right.is_empty();
    }
    if left[0].byte_range.start != right[0].byte_range.start {
        return false;
    }
    let mut left_index = 0_usize;
    let mut right_index = 0_usize;
    let mut position = left[0].byte_range.start;

    while let (Some(left_span), Some(right_span)) = (left.get(left_index), right.get(right_index)) {
        if left_span.byte_range.start > position
            || right_span.byte_range.start > position
            || left_span.foreground != right_span.foreground
            || left_span.bold != right_span.bold
            || left_span.italic != right_span.italic
            || left_span.underline != right_span.underline
        {
            return false;
        }
        position = left_span.byte_range.end.min(right_span.byte_range.end);
        if left_span.byte_range.end == position {
            left_index += 1;
        }
        if right_span.byte_range.end == position {
            right_index += 1;
        }
    }

    left_index == left.len() && right_index == right.len()
}

fn syntax_workspace_upper_bound(line_len: usize) -> Option<usize> {
    const PARSER_BYTES_PER_INPUT_BYTE: usize = 32;
    let per_input = size_of::<SyntaxSpan>()
        .checked_add(size_of::<(Style, &str)>())?
        .checked_add(PARSER_BYTES_PER_INPUT_BYTE)?;
    line_len
        .max(1)
        .checked_mul(per_input)?
        .checked_add(line_len.checked_add(1)?.checked_mul(2)?)
        .and_then(|bytes| bytes.checked_add(64 * 1024))
}

fn detect_syntax<'a>(
    syntaxes: &'a SyntaxSet,
    path: Option<&str>,
    first_line: Option<&str>,
) -> Option<&'a syntect::parsing::SyntaxReference> {
    let path_match = path.and_then(|path| {
        let path = Path::new(path);
        let file_name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("");
        let extension = path
            .extension()
            .and_then(|value| value.to_str())
            .unwrap_or("");
        // JSX は JSX を内包する TypeScriptReact grammar へ割り当てる。TSX と同じ parse state
        // を使うことで、タグと
        // JavaScript expression の境界を plain JavaScript grammar より細かく保持できる。
        let jsx = extension
            .eq_ignore_ascii_case("jsx")
            .then(|| syntaxes.find_syntax_by_name("TypeScriptReact"))
            .flatten();
        jsx.or_else(|| syntaxes.find_syntax_by_extension(file_name))
            .or_else(|| syntaxes.find_syntax_by_extension(extension))
    });
    path_match.or_else(|| {
        first_line
            .filter(|line| line.len() <= MAX_SYNTAX_LINE_BYTES && line.starts_with("#!"))
            .and_then(|line| syntaxes.find_syntax_by_first_line(line))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_replay_needs_the_same_line_and_incoming_state() {
        let engine = SyntaxEngine::new().unwrap();
        let ledger = DerivedMemoryLedger::new();
        let lines = ["fn f() {", "let number = 1;", "let text = \"ok\";", "}"].map(String::from);
        let open = || {
            engine
                .session(Some("file.rs"), None, ThemeChoice::Dark)
                .unwrap()
                .unwrap()
        };
        let mut reference = open();
        let (_, mut probe) = engine
            .probe_baseline(reference.syntax, &lines, &ledger)
            .unwrap();
        assert!(probe.next(&lines[0], &reference.state.parse).is_none());
        reference.highlight_line(&lines[0]).unwrap();
        assert!(probe.next(&lines[1], &reference.state.parse).is_some());
        assert!(
            probe
                .next("let text = 1;", &reference.state.parse)
                .is_none()
        );
        reference.highlight_line("/*").unwrap();
        assert!(probe.next(&lines[3], &reference.state.parse).is_none());
        drop(probe);

        let mut session = engine
            .session_with_inferred_continuation(
                Some("file.rs"),
                None,
                ThemeChoice::Dark,
                &lines,
                &ledger,
            )
            .unwrap()
            .unwrap();
        assert!(session.replay.is_some());
        let mut reference = open();
        for line in &lines {
            assert_eq!(
                session.highlight_line(line).unwrap(),
                reference.highlight_line(line).unwrap()
            );
        }
        assert!(session.replay.is_none());
        drop(session);
        assert_eq!(ledger.snapshot().total_reserved_bytes(), Some(0));
    }

    #[test]
    fn cached_transitions_preserve_regions_and_budget_across_lexical_states() {
        let engine = SyntaxEngine::new().unwrap();
        let ledger = DerivedMemoryLedger::new();
        let mut cache = SyntaxCache::new(&ledger).unwrap();
        for path in ["source.rs", "source.ts", "source.py", "source.txt"] {
            for theme in [ThemeChoice::Dark, ThemeChoice::Light] {
                let mut reference = engine.session(Some(path), None, theme).unwrap().unwrap();
                let mut session = engine
                    .session_with_budget(Some(path), None, theme, &ledger)
                    .unwrap()
                    .unwrap();
                let lines = [
                    "",
                    "let value = 1;",
                    "/*",
                    "let value = 1;",
                    "",
                    "*/",
                    "let value = 1;",
                    "/*",
                    "let value = 1;",
                    "",
                    "*/",
                    "let value = 1;",
                    "r###\"",
                    "日本語",
                    "/* foo */",
                    "\"###",
                    "\"\"\"",
                    "let value = 1;",
                    "\"\"\"",
                ];
                for line in lines {
                    let expected = reference.highlight_line(line).unwrap();
                    let result = session
                        .highlight_line_with_budget(line, &ledger, Some(&mut cache))
                        .unwrap()
                        .unwrap();
                    let HighlightedLine::Styled(mut spans) = expected else {
                        unreachable!()
                    };
                    for span in &mut spans {
                        span.byte_range.start += 1;
                        span.byte_range.end += 1;
                    }
                    assert_eq!(&result.spans[..], spans);
                    let bytes = spans.capacity() * size_of::<SyntaxSpan>();
                    assert_eq!(
                        result.lease.as_ref().map(DerivedMemoryLease::bytes),
                        Some(bytes)
                    );
                    // 逆参照のある ParseState は Oniguruma の領域ポインタも比較するため、
                    // 独立に読んだ状態の一致は scope と後続行の span で検証する。
                    assert_eq!(reference.state.highlight, session.state.highlight);
                }
            }
        }
        assert_eq!(cache.entries.len(), SyntaxCache::SLOTS);
        drop(cache);
        assert_eq!(ledger.snapshot().total_reserved_bytes(), Some(0));
    }

    #[test]
    fn cached_context_replays_transitions_and_resets_after_skipped_input() {
        let engine = SyntaxEngine::new().unwrap();
        let ledger = DerivedMemoryLedger::new();
        let mut cache = SyntaxCache::new(&ledger).unwrap();
        let open = || {
            engine
                .session(Some("a.rs"), None, ThemeChoice::Dark)
                .unwrap()
                .unwrap()
        };
        let mut old = open();
        let mut new = open();
        for line in ["/*", "let value = 1;", "*/", "let value = 1;"] {
            let expected = old.highlight_line_inner(line, Some(&mut cache)).unwrap();
            let entries = cache.entries.len();
            let actual = new.highlight_line_inner(line, Some(&mut cache)).unwrap();
            assert_eq!(actual, expected);
            assert!(old.state == new.state);
            assert_eq!(cache.entries.len(), entries);
        }
        old.highlight_line_inner("/*", Some(&mut cache)).unwrap();
        old.reset_after_skipped_line();
        assert_eq!(
            old.highlight_line_inner("let value = 1;", Some(&mut cache))
                .unwrap(),
            open().highlight_line("let value = 1;").unwrap()
        );
    }

    #[test]
    fn ascii_grammar_matches_unicode_grammar_for_identifiers_and_literals() {
        let unicode = SyntaxEngine::new().unwrap();
        let ascii = SyntaxEngine::for_input(true).unwrap();
        for path in [
            "src/lib.rs",
            "src/index.ts",
            "src/app.tsx",
            "src/go.go",
            "data.json",
            "lib.py",
            "README.md",
        ] {
            let mut reference = unicode
                .session(Some(path), None, ThemeChoice::Dark)
                .unwrap()
                .unwrap();
            let mut session = ascii
                .session(Some(path), None, ThemeChoice::Dark)
                .unwrap()
                .unwrap();
            for line in [
                "pub fn item_32<T: Copy>(value: T) -> T { value }",
                "const $data = input.map(({ id, name }) => ({ id, name }));",
                "type Props_1 = { readonly title: string };",
                "export const Header = ({ title }: Props_1) => <div>{title}</div>;",
                "const re = /[a-zA-Z_]+\\d+/gi;",
                "let text = r##\"raw",
                "foo.bar($abc123)",
                "\"##;",
                "/*",
                "const $x = 42;",
                " */",
                "// _id = 99",
            ] {
                assert_eq!(
                    session.highlight_line(line).unwrap(),
                    reference.highlight_line(line).unwrap()
                );
            }
        }
    }

    #[test]
    fn path_detection_does_not_read_repository_files() {
        let engine = SyntaxEngine::new().unwrap();
        let syntax = detect_syntax(engine.syntaxes, Some("not/on/disk/main.rs"), None).unwrap();
        assert_eq!(syntax.name, "Rust");
    }

    #[test]
    fn detects_swift_typescript_and_jsx_family_extensions() {
        let engine = SyntaxEngine::new().unwrap();
        let syntaxes = engine.syntaxes;
        let cases = [
            ("main.swift", "Swift"),
            ("main.ts", "TypeScript"),
            ("component.tsx", "TypeScriptReact"),
            ("component.jsx", "TypeScriptReact"),
        ];

        for (path, expected) in cases {
            let syntax = detect_syntax(syntaxes, Some(path), None)
                .unwrap_or_else(|| panic!("{path} should have a syntax"));
            assert_eq!(syntax.name, expected, "unexpected syntax for {path}");
        }
    }

    #[test]
    fn shebang_is_used_only_as_fallback() {
        let engine = SyntaxEngine::new().unwrap();
        let syntax = detect_syntax(
            engine.syntaxes,
            Some("script"),
            Some("#!/usr/bin/env python3"),
        )
        .unwrap();
        assert!(syntax.name.contains("Python"));
    }

    #[test]
    fn non_shebang_first_line_does_not_guess_a_syntax() {
        let engine = SyntaxEngine::new().unwrap();
        assert!(
            detect_syntax(
                engine.syntaxes,
                Some("unknown"),
                Some("<?xml version=\"1.0\"?>"),
            )
            .is_none()
        );
    }

    #[test]
    fn oversized_lines_fall_back_to_plain() {
        let engine = SyntaxEngine::new().unwrap();
        let request = SyntaxRequest {
            generation: 1,
            request_id: 1,
            path: Some("large.rs".to_owned()),
            first_line: None,
            lines: Arc::from(["x".repeat(MAX_SYNTAX_LINE_BYTES + 1)]),
            theme: ThemeChoice::Dark,
        };
        assert_eq!(
            engine.highlight(&request).unwrap(),
            vec![HighlightedLine::Plain]
        );
    }

    #[test]
    fn oversized_line_resets_unknown_parse_state() {
        let engine = SyntaxEngine::new().unwrap();
        let request = SyntaxRequest {
            generation: 1,
            request_id: 1,
            path: Some("large.rs".to_owned()),
            first_line: None,
            lines: Arc::from([
                "/* open comment".to_owned(),
                "x".repeat(MAX_SYNTAX_LINE_BYTES + 1),
                "let value = 1;".to_owned(),
            ]),
            theme: ThemeChoice::Dark,
        };
        let output = engine.highlight(&request).unwrap();

        let standalone = SyntaxRequest {
            generation: 2,
            request_id: 2,
            path: Some("large.rs".to_owned()),
            first_line: None,
            lines: Arc::from(["let value = 1;".to_owned()]),
            theme: ThemeChoice::Dark,
        };
        assert_eq!(output[2], engine.highlight(&standalone).unwrap()[0]);
    }

    #[test]
    fn synthetic_newline_closes_single_line_context() {
        let engine = SyntaxEngine::new().unwrap();
        let request = SyntaxRequest {
            generation: 1,
            request_id: 1,
            path: Some("main.rs".to_owned()),
            first_line: None,
            lines: Arc::from(["// comment".to_owned(), "let value = 1;".to_owned()]),
            theme: ThemeChoice::Dark,
        };
        let output = engine.highlight(&request).unwrap();
        let standalone = SyntaxRequest {
            generation: 2,
            request_id: 2,
            path: Some("main.rs".to_owned()),
            first_line: None,
            lines: Arc::from(["let value = 1;".to_owned()]),
            theme: ThemeChoice::Dark,
        };
        assert_eq!(output[1], engine.highlight(&standalone).unwrap()[0]);
        let HighlightedLine::Styled(first_spans) = &output[0] else {
            panic!("expected styled comment");
        };
        let HighlightedLine::Styled(second_spans) = &output[1] else {
            panic!("expected styled source");
        };
        assert!(
            first_spans
                .iter()
                .all(|span| span.byte_range.end <= "// comment".len())
        );
        assert!(
            second_spans
                .iter()
                .all(|span| span.byte_range.end <= "let value = 1;".len())
        );
    }

    #[test]
    fn budgeted_session_keeps_state_and_output_charged_until_each_owner_drops() {
        let engine = SyntaxEngine::new().unwrap();
        let ledger = DerivedMemoryLedger::new();
        let line = "let value = 1;";
        let mut session = engine
            .session_with_budget(Some("src/main.rs"), Some(line), ThemeChoice::Dark, &ledger)
            .unwrap()
            .unwrap();
        assert_eq!(
            ledger
                .snapshot()
                .reserved_bytes(DerivedMemoryPool::DecorationWorkspace),
            SYNTAX_STATE_BASE_BYTES
        );

        let output = session
            .highlight_line_with_budget(line, &ledger, None)
            .unwrap()
            .unwrap();
        let state_bytes =
            SYNTAX_STATE_BASE_BYTES + line.len() * SyntaxSession::STATE_BYTES_PER_INPUT_BYTE;
        assert!(
            ledger
                .snapshot()
                .reserved_bytes(DerivedMemoryPool::DecorationWorkspace)
                > state_bytes
        );

        drop(output);
        assert_eq!(
            ledger
                .snapshot()
                .reserved_bytes(DerivedMemoryPool::DecorationWorkspace),
            state_bytes
        );
        drop(session);
        assert_eq!(ledger.snapshot().total_reserved_bytes(), Some(0));
    }

    #[test]
    fn syntax_session_fails_before_construction_when_workspace_is_full() {
        let engine = SyntaxEngine::new().unwrap();
        let ledger = DerivedMemoryLedger::new();
        let held_bytes =
            DerivedMemoryPool::DecorationWorkspace.limit_bytes() - SYNTAX_STATE_BASE_BYTES + 1;
        let held = ledger
            .reserve(DerivedMemoryPool::DecorationWorkspace, held_bytes)
            .unwrap();

        assert!(matches!(
            engine.session_with_budget(
                Some("src/main.rs"),
                Some("fn main() {}"),
                ThemeChoice::Dark,
                &ledger,
            ),
            Err(HighlightError::WorkspaceBudgetExceeded)
        ));
        assert_eq!(
            ledger
                .snapshot()
                .reserved_bytes(DerivedMemoryPool::DecorationWorkspace),
            held_bytes
        );
        drop(held);
        assert_eq!(ledger.snapshot().total_reserved_bytes(), Some(0));
    }

    #[test]
    fn unknown_syntax_drops_the_precharged_state_lease() {
        let engine = SyntaxEngine::new().unwrap();
        let ledger = DerivedMemoryLedger::new();
        assert!(
            engine
                .session_with_budget(
                    Some("unknown.no-such-syntax"),
                    None,
                    ThemeChoice::Dark,
                    &ledger,
                )
                .unwrap()
                .is_none()
        );
        assert_eq!(ledger.snapshot().total_reserved_bytes(), Some(0));
    }
}
