//! Release buildで検索・折り返し・行レイアウト・色付けを個別に測る。入力生成と
//! 正規表現のコンパイルは含めない。文法初期化を含む初回の色付けは highlight_profile で測る。

use std::hint::black_box;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use git_ultrapager::cli::{ThemeChoice, WhitespaceChoice};
use git_ultrapager::decorations::{DecorationComputer, DecorationSet};
use git_ultrapager::direct::{GutterSpec, layout_line, write_direct_decorated_range};
use git_ultrapager::document::DocumentLineReader;
use git_ultrapager::parser::parse_bytes;
use git_ultrapager::search::{ScanRequest, SearchAnchor, SearchDirection, compile_smart_case};
use git_ultrapager::state::{AppState, SearchTask};
use git_ultrapager::text::wrap_hard;
use git_ultrapager::theme::{ColorLevel, Theme};

fn measure<T>(name: &str, mut operation: impl FnMut() -> Result<T>) -> Result<()> {
    let mut samples = [0.0; 9];
    for sample in &mut samples {
        let start = Instant::now();
        let mut iterations = 0;
        loop {
            black_box(operation()?);
            iterations += 1;
            let elapsed = start.elapsed();
            if elapsed >= Duration::from_millis(50) {
                *sample = elapsed.as_secs_f64() * 1e6 / f64::from(iterations);
                break;
            }
        }
    }
    samples.sort_by(f64::total_cmp);
    println!("{name}: median {:.3} us/op", samples[samples.len() / 2]);
    Ok(())
}

fn main() -> Result<()> {
    let text = "1234567,".repeat(131_072);
    let document = parse_bytes(text.repeat(2).as_bytes())?;
    let state = AppState::new(
        Arc::new(document),
        120,
        40,
        4,
        WhitespaceChoice::Ignore,
        true,
    )?;
    for (pattern, offset) in [
        (",", 1024),
        (",", 2 * text.len()),
        (".", 1024),
        ("missing", 2 * text.len()),
    ] {
        let task = SearchTask {
            generation: state.search().generation(),
            document_generation: state.document_generation(),
            compiled: compile_smart_case(pattern)?,
            request: ScanRequest::new(
                SearchDirection::Backward,
                SearchAnchor::at(0, offset),
                NonZeroUsize::MIN,
            ),
            preview: false,
        };
        let result = state.execute_search_task(&task)?;
        println!("match: {:?}", result.found.map(|found| found.byte_range));
        measure(
            &format!("backward 2 MiB including decode pattern={pattern} offset={offset}"),
            || Ok(state.execute_search_task(black_box(&task))?),
        )?;
    }
    measure("wrap 1 MiB ASCII width=120", || {
        Ok(wrap_hard(black_box(&text), 120))
    })?;

    let document = parse_bytes("a\t".repeat(18_000).as_bytes())?;
    let mut reader = DocumentLineReader::new();
    let id = document.line_id_at(0).context("missing line ID")?;
    let line = reader.read(&document, id)?.context("missing line")?;
    measure("layout 36 kB alternating tabs width=20 tab=1", || {
        Ok(layout_line(black_box(&line), 20, 1, GutterSpec::MINIMUM)?)
    })?;
    measure_highlighting()
}

fn measure_highlighting() -> Result<()> {
    let theme = Theme::new(ThemeChoice::Dark, ColorLevel::TrueColor);
    let mut input = String::from(
        "diff --git a/test.ts b/test.ts\n--- a/test.ts\n+++ b/test.ts\n@@ -1,3001 +1,3001 @@\n-let itemCount = 1;\n+let itemCount = 3;\n",
    );
    input.push_str(
        &"   user.items.filter((item) => item.active).map(({ id, name }) => ({ id, name }));\n"
            .repeat(3000),
    );
    let document = parse_bytes(input.as_bytes())?;
    let computer = DecorationComputer::new();
    let mut active = computer.compute(&document, &theme, WhitespaceChoice::Ignore)?;
    measure(
        "highlight TypeScript 3000 repeated context lines, warm grammar",
        || {
            Ok(DecorationSet::compute(
                black_box(&document),
                &theme,
                WhitespaceChoice::Ignore,
            )?)
        },
    )?;
    measure("toggle whitespace on the same TypeScript diff", || {
        let next = match active.whitespace() {
            WhitespaceChoice::Ignore => WhitespaceChoice::Show,
            WhitespaceChoice::Show => WhitespaceChoice::Ignore,
        };
        active = computer.compute(black_box(&document), &theme, next)?;
        black_box(&active);
        Ok(())
    })?;

    let values = vec!["1"; 6000].join(",");
    let patch = format!(
        "diff --git a/data.json b/data.json\n--- a/data.json\n+++ b/data.json\n@@ -0,0 +1 @@\n+[{values}]\n"
    );
    let document = parse_bytes(patch.as_bytes())?;
    let colors = DecorationSet::compute(&document, &theme, WhitespaceChoice::Ignore)?;
    let mut output = Vec::new();
    measure(
        "render 6000 JSON numbers, precomputed styles, width=32768",
        || {
            output.clear();
            write_direct_decorated_range(
                &mut output,
                &document,
                &colors,
                &theme,
                0..document.line_count(),
                32768,
                4,
            )?;
            black_box(&output);
            Ok(())
        },
    )?;
    Ok(())
}
