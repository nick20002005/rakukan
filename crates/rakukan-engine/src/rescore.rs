//! 長文変換の n-best を辞書との整合で並べ替える。
//!
//! # なぜ必要か
//!
//! 辞書は **読み全体の完全一致** でしか引かれない。`しじぶん` 単独なら
//! ユーザー辞書 / MOZC 辞書が `指示文` を返すのに、
//! `しじぶんもそんなにこまかくはなさそうだし` と伸びた瞬間に辞書は一切
//! 寄与せず、区切りは LLM の勘だけで決まる。読点が無い文はブロック分割も
//! されないので、長文ほど「辞書に載っている語なのに出ない」が起きる。
//!
//! そこで **候補の集合は変えずに順序だけ** 触る。LLM が返した n-best の
//! それぞれについて「表層を読みへ割り戻し、各語が辞書に載っているか」を見て、
//! 辞書との一致が最も強い候補を先頭へ繰り上げる。n-best の中に正しい区切りが
//! 居るのに 2 番目以降で埋もれている、という取りこぼしを拾うのが目的。
//!
//! # 読みの割り戻し
//!
//! `tsf/engine/clause.rs` と同じ「surface 側から割る」方式。表層を文字種の
//! run に分け、ひらがな・カタカナ・英数記号の run をアンカーとして読みの中に
//! 順に見つけ、漢字 run の読みは前後のアンカーに挟まれた区間として確定する。
//! アンカーが 1 つでも見つからなければ割らない（推測で割らない）。
//!
//! 🔴 **候補を増やしも減らしもしない**。順序だけを入れ替える。候補リストへ
//! 何かを差し込む実装は「実候補 0 件の瞬間」に preview を壊してきた
//! （engine の短文予測で 3 回踏んだ）ので、ここでは集合を触らない。

use crate::kana::katakana_to_hiragana;
use rakukan_dict::DictStore;
use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

/// 得点に数える run の最小読み長。単漢字（`は` → `葉` 等）は辞書に載って
/// いても偶然一致しやすく、雑音にしかならないので除く。
const MIN_RUN_READING_CHARS: usize = 2;

/// 辞書の出自ごとの重み。ユーザー辞書 > 学習履歴 > MOZC 辞書。
/// 「登録したのに長文で出ない」を潰すのが主目的なのでユーザー辞書を厚くする。
const WEIGHT_USER: f64 = 3.0;
const WEIGHT_LEARN: f64 = 2.0;
const WEIGHT_DICT: f64 = 1.0;

/// MOZC 辞書を引くときの候補上限。同音異義が多い読みでも表層一致を
/// 取りこぼさない程度に広く取る。
const DICT_LOOKUP_LIMIT: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RunKind {
    /// 読みにそのまま現れる（アンカー）
    Hiragana,
    /// ひらがなへ落とせば読みにそのまま現れる（アンカー）
    Katakana,
    /// 英数字・記号。読みにそのまま現れる（アンカー）
    Literal,
    /// 読みの長さが不明。前後のアンカーから逆算する
    Kanji,
}

fn classify(c: char) -> RunKind {
    match c {
        'ぁ'..='ゖ' | 'ゝ' | 'ゞ' => RunKind::Hiragana,
        'ァ'..='ヶ' | 'ヽ' | 'ヾ' | '・' => RunKind::Katakana,
        // 長音符は直前の run に吸わせる（`runs()` 側で処理）。単独ならカタカナ。
        'ー' => RunKind::Katakana,
        c if c.is_ascii_alphanumeric() => RunKind::Literal,
        'Ａ'..='Ｚ' | 'ａ'..='ｚ' | '０'..='９' => RunKind::Literal,
        c if c.is_ascii_punctuation() || c.is_ascii_whitespace() => RunKind::Literal,
        // 全角の句読点も読みにそのまま現れる。漢字扱いにすると `、後` が 1 つの漢字 run に
        // なり、読点の直後の語（`あと、後で`）を語として扱えない。
        '、' | '。' | '！' | '？' => RunKind::Literal,
        _ => RunKind::Kanji,
    }
}

fn runs(surface: &str) -> Vec<(RunKind, String)> {
    let mut out: Vec<(RunKind, String)> = Vec::new();
    for c in surface.chars() {
        let kind = classify(c);
        match out.last_mut() {
            Some((last_kind, text))
                if *last_kind == kind || (c == 'ー' && *last_kind == RunKind::Hiragana) =>
            {
                text.push(c);
            }
            _ => out.push((kind, c.to_string())),
        }
    }
    out
}

/// アンカー run の「読みに現れるはずの文字列」。漢字 run は `None`。
fn anchor_text(kind: RunKind, text: &str) -> Option<String> {
    match kind {
        RunKind::Hiragana | RunKind::Literal => Some(text.to_string()),
        RunKind::Katakana => Some(katakana_to_hiragana(text)),
        RunKind::Kanji => None,
    }
}

fn find_chars(haystack: &[char], from: usize, needle: &[char]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() || from > haystack.len() - needle.len() {
        return None;
    }
    (from..=haystack.len() - needle.len())
        .find(|&i| haystack[i..i + needle.len()] == *needle)
}

/// 表層 run と、そこに割り当てた読み。
struct AlignedRun {
    kind: RunKind,
    surface: String,
    reading: String,
}

/// 表層を run に割り、各 run の読みを逆算する。割れなければ `None`。
fn align(reading: &str, surface: &str) -> Option<Vec<AlignedRun>> {
    if reading.is_empty() || surface.is_empty() {
        return None;
    }
    let r: Vec<char> = reading.chars().collect();
    let runs = runs(surface);

    let mut run_readings: Vec<Option<(usize, usize)>> = vec![None; runs.len()];
    let mut pos = 0usize;
    let mut pending_kanji: Option<usize> = None;

    for (i, (kind, text)) in runs.iter().enumerate() {
        let Some(anchor) = anchor_text(*kind, text) else {
            // 漢字 run。次のアンカーが来るまで長さを決められない。
            if pending_kanji.is_some() {
                return None;
            }
            pending_kanji = Some(i);
            continue;
        };
        let needle: Vec<char> = anchor.chars().collect();
        let hit = if pending_kanji.is_some() {
            // 漢字の読みは最低 1 文字。pos ちょうどで見つかっても採用しない。
            find_chars(&r, pos + 1, &needle)?
        } else {
            let at = find_chars(&r, pos, &needle)?;
            if at != pos {
                // 保留中の漢字が無いのにずれている＝読みと表層が対応していない。
                return None;
            }
            at
        };
        if let Some(k) = pending_kanji.take() {
            run_readings[k] = Some((pos, hit));
        }
        run_readings[i] = Some((hit, hit + needle.len()));
        pos = hit + needle.len();
    }

    if let Some(k) = pending_kanji.take() {
        if pos >= r.len() {
            return None;
        }
        run_readings[k] = Some((pos, r.len()));
        pos = r.len();
    }
    if pos != r.len() {
        return None;
    }

    let mut out = Vec::with_capacity(runs.len());
    for (i, (kind, text)) in runs.into_iter().enumerate() {
        let (rs, re) = run_readings[i]?;
        out.push(AlignedRun {
            kind,
            surface: text,
            reading: r[rs..re].iter().collect(),
        });
    }
    Some(out)
}

/// 語頭以外の濁音を一つだけ清音へ戻す（半濁音は対象外）。
fn unvoiced_readings(reading: &str) -> Vec<String> {
    let chars: Vec<char> = reading.chars().collect();
    let voiced = "がぎぐげござじずぜぞだぢづでどばびぶべぼ";
    let plain: Vec<char> = "かきくけこさしすせそたちつてとはひふへほ".chars().collect();
    chars
        .iter()
        .enumerate()
        .skip(1)
        .filter_map(|(i, c)| {
            let k = voiced.chars().position(|v| v == *c)?;
            let mut variant = chars.clone();
            variant[i] = plain[k];
            Some(variant.into_iter().collect())
        })
        .collect()
}

/// 文全体または一意な文節を、確定表記の同じ読み区間へ対応付ける。
pub fn surface_for_reading(reading: &str, surface: &str, key: &str) -> Option<String> {
    if reading == key {
        return Some(surface.to_string());
    }
    if key.is_empty() {
        return None;
    }
    let mut matches = reading.match_indices(key);
    let (byte, _) = matches.next()?;
    if matches.next().is_some() {
        return None;
    }
    let start = reading[..byte].chars().count();
    let end = start + key.chars().count();
    let runs = align(reading, surface)?;
    let cuts = reading_cut_points(&runs, reading.chars().count());
    let chars: Vec<char> = surface.chars().collect();
    Some(chars[cuts[start]?..cuts[end]?].iter().collect())
}

/// 確定した文全体 `(reading, surface)` のうち、控え `(key, offered)` が当たる区間で
/// 選び直された語を返す。
///
/// 控えは打鍵途中の読み（`…もと`）ごとにもあるので、区間の端で切れた run
/// （`求める` の `求`）を語と取り違えやすい。語の境目は確定した文全体の割り戻しで
/// 判定し、全体でも 1 つの run になっていて助詞で切れるものだけを返す。
pub fn corrected_words_in(
    reading: &str,
    surface: &str,
    key: &str,
    offered: &str,
) -> Vec<(String, String, String)> {
    let start = if reading == key {
        0
    } else {
        let mut matches = reading.match_indices(key);
        let Some((byte, _)) = matches.next() else {
            return Vec::new();
        };
        if matches.next().is_some() {
            return Vec::new();
        }
        reading[..byte].chars().count()
    };
    let Some(accepted) = surface_for_reading(reading, surface, key) else {
        return Vec::new();
    };
    let Some(full) = align(reading, surface) else {
        return Vec::new();
    };
    // 全体の run を読みの区間で引けるようにする: (開始, 終了) → 添字
    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(full.len());
    let mut pos = 0usize;
    for run in &full {
        let end = pos + run.reading.chars().count();
        spans.push((pos, end));
        pos = end;
    }
    let key_runs = align(key, &accepted);
    corrected_words(key, offered, &accepted)
        .into_iter()
        .filter(|(r, w, from)| {
            // 変換前のかなのまま控えられていた（打鍵に変換が追いついていない）なら、
            // LLM が割ったのではない。
            if from == r {
                return false;
            }
            // 控えの区間内での位置を求め、全体の run と突き合わせる。
            let Some(runs) = key_runs.as_ref() else {
                return false;
            };
            let mut p = 0usize;
            let mut local = None;
            for run in runs {
                let n = run.reading.chars().count();
                if run.reading == *r && run.surface == *w {
                    local = Some((p, p + n));
                    break;
                }
                p += n;
            }
            let Some((ls, le)) = local else {
                return false;
            };
            let Some(i) = spans
                .iter()
                .position(|&(s, e)| s == start + ls && e == start + le)
            else {
                return false;
            };
            full[i].surface == *w
                && soft_boundary_ok(i.checked_sub(1).map(|j| &full[j]), full.get(i + 1))
        })
        .collect()
}

/// 確定側の漢字・カタカナ run を提示側と比較し、安全に切れる差分だけ返す。
pub fn corrected_words(
    reading: &str,
    offered: &str,
    accepted: &str,
) -> Vec<(String, String, String)> {
    let (Some(before), Some(after)) = (align(reading, offered), align(reading, accepted)) else {
        tracing::debug!(%reading, "learn: split word alignment uncertain");
        return Vec::new();
    };
    let cuts = reading_cut_points(&before, reading.chars().count());
    let original: Vec<char> = offered.chars().collect();
    // 提示側の run の表層上の開始位置。区間の内側に run の切れ目がある＝LLM が割った。
    let before_starts: Vec<usize> = before
        .iter()
        .scan(0usize, |p, run| {
            let s = *p;
            *p += run.surface.chars().count();
            Some(s)
        })
        .collect();
    let mut pos = 0;
    let mut words = Vec::new();
    for (i, run) in after.iter().enumerate() {
        let end = pos + run.reading.chars().count();
        // 直後が活用語尾なら run は語幹（`揃える` の `揃`）。単語として覚えると
        // 文中の別の語（`ソロ`）を塗り替えるので、助詞で切れる語だけを学習する。
        let boundary_ok = soft_boundary_ok(i.checked_sub(1).map(|j| &after[j]), after.get(i + 1));
        if boundary_ok
            && (2..=10).contains(&(end - pos))
            && has_kanji_or_katakana(&run.surface)
            && run
                .surface
                .chars()
                .all(|c| matches!(c, '一'..='鿿' | '々' | 'ァ'..='ヶ' | 'ー'))
        {
            if let (Some(a), Some(b)) = (cuts[pos], cuts[end]) {
                let from: String = original[a..b].iter().collect();
                // 1 つの run のままの同音語の選び直し（`方`→`肩`、`行動`→`公道`）は
                // 文脈で選んだもので、`apply_learned_runs` の担当。ここでは覚えない。
                let split_by_llm = before_starts.iter().any(|&p| a < p && p < b);
                if split_by_llm && from != run.surface {
                    words.push((run.reading.clone(), run.surface.clone(), from));
                }
            } else {
                tracing::debug!(%reading, "learn: split word boundary uncertain");
            }
        }
        pos = end;
    }
    words
}

/// run 1 つぶんの辞書一致の重み。
fn run_weight(store: &DictStore, reading: &str, surface: &str) -> Option<f64> {
    if store.lookup_user(reading).iter().any(|c| c == surface) {
        return Some(WEIGHT_USER);
    }
    if store.lookup_learn(reading).iter().any(|c| c == surface) {
        return Some(WEIGHT_LEARN);
    }
    if store
        .lookup_dict(reading, DICT_LOOKUP_LIMIT)
        .iter()
        .any(|c| c == surface)
    {
        return Some(WEIGHT_DICT);
    }
    if unvoiced_readings(reading).iter().any(|r| {
        store
            .lookup_dict(r, DICT_LOOKUP_LIMIT)
            .iter()
            .any(|c| c == surface)
    }) {
        return Some(WEIGHT_DICT * 0.9);
    }
    None
}

/// 候補 1 件の辞書一致スコア。割り戻せなければ `None`。
///
/// 読み長の **二乗** で効かせるのは、同じ読みを短く刻んだ区切りに負けない
/// ようにするため。`しじぶん` は `指示文`(4²=16) と `指示`+`分`(2²+2²=8) が
/// 一致文字数では並ぶので、長い語を選ぶ力が要る（IME の最長一致に相当）。
///
/// 動詞・形容詞の語幹（`作`＝`つく`）は活用のせいで辞書に一致しないが、
/// それは全候補に等しく効くので相対比較は壊れない。
pub fn dict_agreement_score(store: &DictStore, reading: &str, surface: &str) -> Option<f64> {
    let runs = align(reading, surface)?;
    let r: Vec<char> = reading.chars().collect();
    let mut pos = 0usize;
    let mut total = 0.0;
    for (idx, run) in runs.iter().enumerate() {
        let n = run.reading.chars().count();
        pos += n;
        if !matches!(run.kind, RunKind::Kanji | RunKind::Katakana) {
            continue;
        }
        // 漢字 1 文字に読みは最低 1 文字。`乃木坂` に `の` だけが当たるような
        // 割り当ては、表層が読みを食い違えている（読みに無い文字を足している）。
        // ただし align は次のアンカーを最初の出現で取るので、そのアンカーが読みの
        // 先にもう一度現れるなら割り当てのほうが怪しい（`一応持ち込んで` の `ち` が
        // `いち` に当たって `一応持` = `い` になる）。そのときは減点しない。
        let kanji_chars = run.surface.chars().count();
        if run.kind == RunKind::Kanji
            && n < kanji_chars
            && run.surface.chars().all(is_kanji)
        {
            let ambiguous = runs
                .get(idx + 1)
                .and_then(|next| anchor_text(next.kind, &next.surface))
                .map(|a| {
                    let needle: Vec<char> = a.chars().collect();
                    find_chars(&r, pos + 1, &needle).is_some()
                })
                .unwrap_or(false);
            if !ambiguous {
                total -=
                    MISREAD_PENALTY_WEIGHT * WEIGHT_DICT * (kanji_chars * kanji_chars) as f64;
            }
            continue;
        }
        if n < MIN_RUN_READING_CHARS {
            continue;
        }
        if let Some(w) = run_weight(store, &run.reading, &run.surface) {
            total += w * (n * n) as f64;
        } else if run.kind == RunKind::Kanji {
            let next = r.get(pos).copied();
            if let Some(penalty) = misread_penalty(store, &run.reading, &run.surface, next) {
                total -= penalty;
            } else {
                total += kanji_compound_score(store, &run.reading, &run.surface);
            }
        }
    }
    Some(total)
}

/// 読み違いの判定で走査する辞書の読みの上限。
const MISREAD_MAX_SCAN: usize = 2000;

/// 読み違いと判定した漢字 run の減点の係数（辞書語の読み長の二乗に掛ける）。
///
/// 一致した語の加点（係数 1）より重くして、読み違いを含む候補が
/// `promote_dict_agreeing` の `min_gain` を越えて確実に追い越されるようにする。
const MISREAD_PENALTY_WEIGHT: f64 = 2.0;

/// 濁点・半濁点と小書きを外した、読みの比較用の形。
fn loose_kana(c: char) -> char {
    const FROM: &str = "がぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽぁぃぅぇぉっゃゅょゎ";
    const TO: &str = "かきくけこさしすせそたちつてとはひふへほはひふへほあいうえおつやゆよわ";
    match FROM.chars().position(|f| f == c) {
        Some(i) => TO.chars().nth(i).unwrap_or(c),
        None => c,
    }
}

/// 2 つの読みの編集距離が 1 か（挿入・削除・置換のどれか 1 回）。
fn edit_distance_is_one(a: &[char], b: &[char]) -> bool {
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    match long.len() - short.len() {
        0 => short.iter().zip(long).filter(|(x, y)| x != y).count() == 1,
        1 => {
            let head = short.iter().zip(long).take_while(|(x, y)| x == y).count();
            short[head..] == long[head + 1..]
        }
        _ => false,
    }
}

/// LLM が「読みが 1 文字違う辞書語」を書いた漢字 run を見つけ、減点幅を返す。
///
/// 実例（2026-12-07）: `すこしのぎざぎざ` が `少し乃木坂ぎざ` になった。`乃木坂` は
/// 辞書では `のぎざか` で、割り戻した読み `のぎざ` には `か` が無い。この run は
/// 辞書に丸ごとは当たらないので従来は `乃木`（のぎ）の分だけ加点され、正しい
/// `少しのギザギザを直す` との差が `min_gain` に届かず LLM の並びのまま残っていた。
///
/// 判定は「表層が辞書に別の読みで載っていて、その読みと割り戻した読みの
/// 編集距離が 1」のときだけ。濁点・小書きの違い（連濁など）は読み違いとしない。
/// 読みの先頭 n-1 文字で前方一致を引くので、拾えるのは末尾付近の食い違いまで。
fn misread_penalty(
    store: &DictStore,
    reading: &str,
    surface: &str,
    next: Option<char>,
) -> Option<f64> {
    let r: Vec<char> = reading.chars().collect();
    if r.len() < 3 || surface.chars().count() < 2 || !surface.chars().all(is_kanji) {
        return None;
    }
    let prefix: String = r[..r.len() - 1].iter().collect();
    let r_loose: Vec<char> = r.iter().map(|&c| loose_kana(c)).collect();
    let hit = store
        .dict_readings_with_surface(&prefix, surface, MISREAD_MAX_SCAN)
        .into_iter()
        .find(|dict_reading| {
            let d: Vec<char> = dict_reading.chars().collect();
            let d_loose: Vec<char> = d.iter().map(|&c| loose_kana(c)).collect();
            // 送り仮名（`先払` に `さきばら`、辞書は `さきばらい` で次の読みが `い`）は
            // 読みの続きに辞書の残りがあるだけなので読み違いではない。
            let okurigana = d.len() == r.len() + 1
                && d.starts_with(&r)
                && next == d.last().copied();
            !okurigana && d_loose != r_loose && edit_distance_is_one(&d, &r)
        })?;
    let n = hit.chars().count();
    tracing::debug!(
        reading = %reading,
        surface = %surface,
        dict_reading = %hit,
        "rescore: misread kanji run"
    );
    Some(MISREAD_PENALTY_WEIGHT * WEIGHT_DICT * (n * n) as f64)
}

/// 漢字 1 文字あたりの読みの最大長。辞書に無い漢字を読み飛ばす幅に使う。
const MAX_READING_PER_KANJI: usize = 4;

/// 辞書を引く読み片の最大長（`りんしゃんかいほう` = 9 が入る程度）。
const MAX_PIECE_READING_CHARS: usize = 10;

/// 読み片 1 つに対する辞書表記と重み。出自が重なる表記は重い方を採る。
fn piece_surfaces(store: &DictStore, reading: &str) -> Vec<(Vec<char>, f64)> {
    let mut out: Vec<(Vec<char>, f64)> = Vec::new();
    let sources = [
        (store.lookup_user(reading), WEIGHT_USER),
        (store.lookup_learn(reading), WEIGHT_LEARN),
        (store.lookup_dict(reading, DICT_LOOKUP_LIMIT), WEIGHT_DICT),
    ];
    for (surfaces, w) in sources {
        for surface in surfaces {
            let chars: Vec<char> = surface.chars().collect();
            // 重みの大きい出自から順に積むので、既出の表記は捨ててよい
            if !out.iter().any(|(s, _)| *s == chars) {
                out.push((chars, w));
            }
        }
    }
    if store.lookup_dict(reading, DICT_LOOKUP_LIMIT).is_empty() {
        for variant in unvoiced_readings(reading) {
            for surface in store.lookup_dict(&variant, DICT_LOOKUP_LIMIT) {
                let chars: Vec<char> = surface.chars().collect();
                if !out.iter().any(|(s, _)| *s == chars) {
                    out.push((chars, WEIGHT_DICT * 0.9));
                }
            }
        }
    }
    out
}

/// 漢字 run が丸ごとは辞書に無いとき、辞書の語の連なりとして採点する。
///
/// 漢字が続くと `麻雀用語` のように 1 つの run になり、`まーじゃんようご` では
/// 辞書に当たらず 0 点になる。一方 `マージャン用語` はカタカナで run が切れるので
/// `マージャン` と `用語` の両方が加点され、LLM が第 1 候補に出した漢字表記を
/// カタカナ表記が追い越していた（麻雀用語・リーチ/立直・ゼッタイ/絶対 など）。
/// そこで読みを区切って辞書を引き、表層の続きがその表記で始まっていれば
/// 片ごとに読み長の二乗で加点する。辞書に無い漢字は 1 文字ずつ 0 点で読み飛ばす。
///
/// 辞書は読み片ごとに 1 回だけ引き、表層側の区切りは引いた表記との前方一致で
/// 決める。打鍵ごとに n-best 全件へ走るので、表層×読みの総当たりにはしない。
fn kanji_compound_score(store: &DictStore, reading: &str, surface: &str) -> f64 {
    let r: Vec<char> = reading.chars().collect();
    let s: Vec<char> = surface.chars().collect();
    if s.len() < 2 || r.len() < MIN_RUN_READING_CHARS {
        return 0.0;
    }
    let mut cache: HashMap<(usize, usize), Vec<(Vec<char>, f64)>> = HashMap::new();
    // best[i][j] = 読み r[..i] と表層 s[..j] を対応させ切ったときの最高点
    let mut best = vec![vec![f64::NEG_INFINITY; s.len() + 1]; r.len() + 1];
    best[0][0] = 0.0;
    for j in 0..s.len() {
        for i in 0..r.len() {
            let base = best[i][j];
            if base == f64::NEG_INFINITY {
                continue;
            }
            // 辞書に無い漢字 1 文字を読み飛ばす（0 点）
            for i2 in i + 1..=(i + MAX_READING_PER_KANJI).min(r.len()) {
                if base > best[i2][j + 1] {
                    best[i2][j + 1] = base;
                }
            }
            // 辞書の語として進む
            for i2 in i + MIN_RUN_READING_CHARS..=(i + MAX_PIECE_READING_CHARS).min(r.len()) {
                // 丸ごとの run は呼び出し側で引き済み
                if i == 0 && i2 == r.len() {
                    continue;
                }
                let n = i2 - i;
                let entries = cache.entry((i, i2)).or_insert_with(|| {
                    let piece: String = r[i..i2].iter().collect();
                    piece_surfaces(store, &piece)
                });
                for (surf, w) in entries.iter() {
                    let j2 = j + surf.len();
                    if j2 > s.len() || s[j..j2] != surf[..] {
                        continue;
                    }
                    let score = base + w * (n * n) as f64;
                    if score > best[i2][j2] {
                        best[i2][j2] = score;
                    }
                }
            }
        }
    }
    best[r.len()][s.len()].max(0.0)
}

/// n-best の中で最も辞書と整合する候補を先頭へ繰り上げる。
///
/// 繰り上げは **先頭候補より `min_gain` 以上勝っているときだけ**。LLM は
/// 文脈（直前の確定文字列）を見て並べているが辞書は見ていないので、僅差で
/// ひっくり返すと文脈で決まる曖昧さ（`きょうはいしゃに` の
/// 「今日は医者」/「今日歯医者」）まで辞書の都合で塗り替えてしまう。
///
/// 実辞書で測った差は、拾いたい取りこぼし（`指示分`→`指示文` が 32、
/// かな残り→`会議資料` が 40、`れーるがん`→`レールガン` が 50）と、
/// 触ってほしくない曖昧さ（`今日は医者`/`今日歯医者` が 18）の間に
/// 開きがある。既定 24.0 はその谷を取ったもの。
///
/// 候補の集合・件数は変えない。
pub fn promote_dict_agreeing(
    store: &DictStore,
    reading: &str,
    candidates: Vec<String>,
    min_reading_chars: usize,
    min_gain: f64,
) -> Vec<String> {
    if candidates.len() < 2 || reading.chars().count() < min_reading_chars {
        return candidates;
    }

    let scores: Vec<f64> = candidates
        .iter()
        .map(|c| dict_agreement_score(store, reading, c).unwrap_or(0.0))
        .collect();

    let top = scores[0];
    let mut best_idx = 0usize;
    let mut best = top;
    for (i, &s) in scores.iter().enumerate().skip(1) {
        if s > best {
            best = s;
            best_idx = i;
        }
    }

    if best_idx == 0 || best - top < min_gain {
        tracing::debug!(
            reading = %reading,
            scores = ?scores,
            "rescore: keep LLM order"
        );
        return candidates;
    }

    let mut out = candidates;
    let promoted = out.remove(best_idx);
    tracing::info!(
        reading = %reading,
        promoted = %promoted,
        from_rank = best_idx,
        score = best,
        top_score = top,
        "rescore: promoted dict-agreeing candidate"
    );
    out.insert(0, promoted);
    out
}

/// 送り仮名として学習キーに含める、漢字 run 直後のひらがなの最大文字数。
/// `重い`・`帰る` は 1、`新しい`・`変わる` は 2。
const INFLECTED_MAX_OKURI_CHARS: usize = 2;

/// 繰り上げを許す、第 1 候補との自信度（平均 log-prob）の差の上限。
///
/// 実ログ 4,330 変換で再生すると、直したい取り違え（`動作が思い`→`重い` が 0.17、
/// `プレビューが思い`→`重い` が 0.06、`もっと起き`→`置き` が 0.13）と、LLM が
/// 文脈で正しく選んでいるもの（`づくりを進めて`→`勧めて` が 1.0）の間に開きがある。
const INFLECTED_MAX_CONFIDENCE_GAP: f32 = 0.4;

/// 送り仮名ではなく助詞として付く文字。`あしの → 足の` のような「語＋助詞」の
/// 学習を、文中の `脚の` の選び直しに使わない。
const INFLECTED_PARTICLE_TAILS: &[char] = &['の', 'を', 'へ'];

/// 直近の変換の自信度を覚えておく件数。打鍵ごとの BG 変換と Space 変換が
/// 入れ替わりで入るので、数件あれば足りる。
const CONFIDENCE_MEMO_CAPACITY: usize = 16;

/// 直近の変換の `(読み, [(候補, 平均 log-prob)])`。
///
/// n-best は文字列だけで TSF との間を往復するので、自信度はここへ別に控えておき、
/// 読みと候補の文字列で引き直す。数字・英字で読みが割られた変換は読みが一致せず
/// 引けないが、そのときは繰り上げないだけで済む。
static CONFIDENCE_MEMO: Mutex<VecDeque<(String, Vec<(String, f32)>)>> =
    Mutex::new(VecDeque::new());

/// 変換器が出した候補の自信度を控える。
pub fn note_confidence(reading: &str, scored: &[(String, f32)]) {
    let Ok(mut memo) = CONFIDENCE_MEMO.lock() else {
        return;
    };
    memo.retain(|(r, _)| r != reading);
    if memo.len() >= CONFIDENCE_MEMO_CAPACITY {
        memo.pop_front();
    }
    memo.push_back((reading.to_string(), scored.to_vec()));
}

/// `top` と `other` の自信度の差（`top - other`）。どちらかが控えに無ければ `None`。
pub fn noted_confidence_gap(reading: &str, top: &str, other: &str) -> Option<f32> {
    let memo = CONFIDENCE_MEMO.lock().ok()?;
    let (_, scored) = memo.iter().find(|(r, _)| r == reading)?;
    let of = |c: &str| scored.iter().find(|(s, _)| s == c).map(|(_, lp)| *lp);
    Some(of(top)? - of(other)?)
}

pub(crate) fn is_kanji(c: char) -> bool {
    matches!(c, '一'..='鿿' | '㐀'..='䶿' | '々')
}

/// `promote_learned_inflection` が選び直した 1 か所。
struct InflectionPick {
    /// 繰り上げる候補の位置（1 以上）
    index: usize,
    /// 学習キー（漢字 run の読み＋送り仮名）
    key: String,
    /// 第 1 候補がその区間に出していた表記
    llm_surface: String,
}

fn learned_inflection_pick(
    store: &DictStore,
    reading: &str,
    candidates: &[String],
    confidence_gap: &dyn Fn(&str, &str) -> Option<f32>,
) -> Option<InflectionPick> {
    if candidates.len() < 2 {
        return None;
    }
    let first = &candidates[0];
    let runs = align(reading, first)?;
    let first_chars: Vec<char> = first.chars().collect();
    let mut spos = 0usize;
    for (i, run) in runs.iter().enumerate() {
        let start = spos;
        let run_len = run.surface.chars().count();
        spos += run_len;
        if run.kind != RunKind::Kanji || !run.surface.chars().all(is_kanji) {
            continue;
        }
        let Some(next) = runs.get(i + 1).filter(|n| n.kind == RunKind::Hiragana) else {
            continue;
        };
        let following: Vec<char> = next.surface.chars().collect();
        for k in 1..=INFLECTED_MAX_OKURI_CHARS.min(following.len()) {
            // 読み全体がその語なら merge 側の完全一致に任せる。
            if start == 0 && run_len + k == first_chars.len() {
                break;
            }
            if INFLECTED_PARTICLE_TAILS.contains(&following[k - 1]) {
                continue;
            }
            let okuri: String = following[..k].iter().collect();
            let key = format!("{}{}", run.reading, okuri);
            let llm_surface = format!("{}{}", run.surface, okuri);
            // 並びは「最後に確定した表記が先頭」。LLM と同じ表記を最後に選んで
            // いるなら、その語は今は LLM の表記で使っている。
            let learned = store.lookup_learn(&key);
            let Some(top) = learned.first() else {
                continue;
            };
            if *top == llm_surface {
                continue;
            }
            // 同じ送り仮名で終わる「漢字＋送り仮名」の形だけを対象にする。
            let Some(stem) = top.strip_suffix(okuri.as_str()) else {
                continue;
            };
            if stem.is_empty() || !stem.chars().all(is_kanji) {
                continue;
            }
            if store.learn_freq(&key, top) < LEARNED_SOFT_MIN_FREQ {
                continue;
            }
            let mut replaced: String = first_chars[..start].iter().collect();
            replaced.push_str(top);
            replaced.extend(&first_chars[start + run_len + k..]);
            if let Some(index) = candidates.iter().position(|c| *c == replaced)
                && confidence_gap(first, &replaced)
                    .is_some_and(|g| g <= INFLECTED_MAX_CONFIDENCE_GAP)
            {
                return Some(InflectionPick {
                    index,
                    key,
                    llm_surface,
                });
            }
        }
    }
    None
}

/// 送り仮名つきの同音語（`思い`/`重い`、`帰る`/`変える`）を、学習で選び直す。
///
/// `apply_learned_runs` は漢字 run の読みだけで学習を引くので、`動作が思い` の
/// `思` は `おも` で引かれ、`おもい → 重い` の学習に当たらない。送り仮名のある
/// 形容詞・動詞はすべてこの形で、単独では何度 `重い` を選んでいても文中では
/// LLM の `思い` がそのまま出ていた。
///
/// そこで漢字 run に直後のひらがなを 1〜2 文字足した読みで学習を引き、最後に
/// 選んだ表記が LLM と違っていて、かつ **その表記へ差し替えた文が n-best の中に
/// あり、LLM の自信度が第 1 候補と僅差の** ときだけ、そちらを先頭へ繰り上げる。
/// LLM 自身が迷っている候補からしか選ばないので、文として成り立たない差し替え
/// （`と思います`→`と重います`）や、文脈ではっきり決まっている語の塗り替えは
/// 起きない。`confidence_gap` は `(第 1 候補, 繰り上げる候補)` の自信度の差を返す。
///
/// 候補の集合・件数は変えない。断られたら（元の第 1 候補が確定されたら）
/// `LearnedRewrite` 経由でその読みに LLM の表記を学習し、次に学習表記を単独で
/// 選び直すまでは繰り上げない。
pub fn promote_learned_inflection(
    store: &DictStore,
    reading: &str,
    candidates: Vec<String>,
    confidence_gap: &dyn Fn(&str, &str) -> Option<f32>,
) -> (Vec<String>, Option<LearnedRewrite>) {
    let Some(pick) = learned_inflection_pick(store, reading, &candidates, confidence_gap) else {
        return (candidates, None);
    };
    let mut out = candidates;
    let promoted = out.remove(pick.index);
    tracing::info!(
        reading = %reading,
        promoted = %promoted,
        from_rank = pick.index,
        key = %pick.key,
        "rescore: promoted learned inflection"
    );
    let rewrite = LearnedRewrite {
        original: out[0].clone(),
        runs: vec![(pick.key, pick.llm_surface)],
    };
    out.insert(0, promoted);
    (out, Some(rewrite))
}

/// 文頭でかな書きに寄せる「で＋否定の条件形」。いずれも先頭の `で` を `出` と読める。
const KANA_COPULA_HEADS: &[&str] = &["でなければ", "でなけりゃ", "でなきゃ", "でないと"];

/// かな書きへ繰り上げを許す、第 1 候補との自信度の差の上限。
///
/// 実ログ（2026-10-21）で `でないとおそくなるのでここにした` は `出ないと…` と
/// `でないと…` の差が 0.08、途中の `でないとおそくなる` で 0.21。単独の
/// `でないと` を文脈から `出ないと` と読んだ時（本当に `出ないと` だった）は 1.28。
const KANA_COPULA_MAX_CONFIDENCE_GAP: f32 = 0.4;

/// 文頭の `でないと`（＝さもないと）が `出ないと` に化けるのを、かな書きへ寄せる。
///
/// LLM は文頭の `でないと…` を `出ないと…` と読みがちで、続きが自然に繋がると
/// 自信度もほとんど差が付かない。読みの頭（区読点の直後＝ブロックの先頭）には
/// `出る` の主語・目的語が来ていないので、接続詞の `でないと` のほうが多い。
///
/// 第 1 候補が `出ないと…` で、頭だけ `でないと` にした文が n-best にあり僅差なら
/// 先頭へ繰り上げる。n-best に無ければ 2 番目に足す（preview は奪わない）。
/// 文中（`いえをでないと`）は読みの頭ではないので対象外。
pub fn prefer_kana_copula_head(
    reading: &str,
    candidates: Vec<String>,
    confidence_gap: &dyn Fn(&str, &str) -> Option<f32>,
) -> Vec<String> {
    let Some(head) = KANA_COPULA_HEADS.iter().find(|h| reading.starts_with(**h)) else {
        return candidates;
    };
    let Some(first) = candidates.first() else {
        return candidates;
    };
    // `出` は `で` と同じ 1 文字なので、頭を差し替えても残りの位置はずれない。
    let kanji_head = format!("出{}", &head['で'.len_utf8()..]);
    let Some(rest) = first.strip_prefix(kanji_head.as_str()) else {
        return candidates;
    };
    let kana = format!("{head}{rest}");
    let mut out = candidates;
    match out.iter().position(|c| *c == kana) {
        Some(index) => {
            if confidence_gap(&out[0], &kana).is_some_and(|g| g <= KANA_COPULA_MAX_CONFIDENCE_GAP) {
                let promoted = out.remove(index);
                tracing::info!(
                    reading = %reading,
                    promoted = %promoted,
                    from_rank = index,
                    "rescore: promoted kana copula head"
                );
                out.insert(0, promoted);
            }
        }
        None => out.insert(1, kana),
    }
    out
}

/// 読みの頭の `どの`（連体詞）が `殿` に化けたのを、かな書きへ戻す。
///
/// LLM は `どのそしきに` を `殿組織に` と読むことがある（2026-10-21 実ログ）。
/// 敬称の `殿` は人名の後ろにしか付かないので、読みの頭（ブロックの先頭）で
/// `どの` と読む `殿` は誤り。先頭を `どの` にした候補を先頭に置き、元の候補は
/// 2 番目に残す。`との`（`殿様`・`殿、…`）は正しいこともあるので対象外。
pub fn prefer_kana_dono_head(reading: &str, candidates: Vec<String>) -> Vec<String> {
    let Some(first) = candidates.first() else {
        return candidates;
    };
    if !reading.starts_with("どの") {
        return candidates;
    }
    let Some(rest) = first.strip_prefix('殿') else {
        return candidates;
    };
    let kana = format!("どの{rest}");
    tracing::info!(reading = %reading, from = %first, to = %kana, "rescore: kana dono head");
    let mut out = candidates;
    out.retain(|c| *c != kana);
    out.insert(0, kana);
    out
}

/// かな書きで覚える語（`いったん`・`あと`）の読みの文字数。
const KANA_WORD_MIN_READING_CHARS: usize = 2;
const KANA_WORD_MAX_READING_CHARS: usize = 6;

/// 漢字 run の途中までをかな書きにした候補（`一旦君` → `いったん君`）を n-best から
/// 繰り上げるときの、平均 log-prob の差の上限。
const KANA_WORD_MAX_CONFIDENCE_GAP: f32 = 0.4;

/// その読みで一番前に居る学習表記が、かな書き（読みそのもの）か。
fn prefers_kana(store: &DictStore, key: &str) -> bool {
    store.lookup_learn(key).first().is_some_and(|s| s == key)
}

/// 候補の読み区間 `[s, e)` の表層が、読みそのもの（かな書き）か。
fn kana_at(reading: &[char], cand: &str, s: usize, e: usize) -> bool {
    let Some(runs) = align(&reading.iter().collect::<String>(), cand) else {
        return false;
    };
    let cuts = reading_cut_points(&runs, reading.len());
    let (Some(x), Some(y)) = (cuts[s], cuts[e]) else {
        return false;
    };
    cand.chars().skip(x).take(y - x).eq(reading[s..e].iter().copied())
}

/// 提示した第 1 候補で漢字だった語を、確定した表記でかな書きに直したもの
/// （`一旦` → `いったん`、`一旦君` → `いったん君`）の読みを返す。
///
/// 選び直した語の学習（`corrected_words`）は漢字・カタカナの語だけを対象にしていて、
/// かな書きへの選び直しは文全体の学習にしか残らなかった。文全体の学習は読みの完全一致
/// でしか効かないので、`いったん` を何度かなで確定しても、次の文ではまた `一旦` に戻る
/// （2026-10-27 本人申告「いったん・あとがよく漢字にされる」）。
///
/// 確定した表記で、その語より後ろに漢字かカタカナが無いものは覚えない。打鍵に変換が
/// 追いつかないまま Enter した文は末尾が生のかなで確定されるので、それをかな書きの
/// 選び直しと取り違えないため。
pub fn corrected_kana_words(reading: &str, offered: &str, accepted: &str) -> Vec<String> {
    let (Some(before), Some(after)) = (align(reading, offered), align(reading, accepted)) else {
        return Vec::new();
    };
    let r: Vec<char> = reading.chars().collect();
    let accepted_chars: Vec<char> = accepted.chars().collect();
    // 確定側の run の (読み開始, 読み終了, 表層開始)
    let mut spans: Vec<(usize, usize, usize)> = Vec::with_capacity(after.len());
    let (mut rp, mut sp) = (0usize, 0usize);
    for run in &after {
        let rn = run.reading.chars().count();
        spans.push((rp, rp + rn, sp));
        rp += rn;
        sp += run.surface.chars().count();
    }
    let mut words: Vec<String> = Vec::new();
    let mut a = 0usize;
    for run in &before {
        let b = a + run.reading.chars().count();
        let start = a;
        a = b;
        if run.kind != RunKind::Kanji || !run.surface.chars().all(is_kanji) {
            continue;
        }
        let Some(i) = spans.iter().position(|&(s, e, _)| s <= start && start < e) else {
            continue;
        };
        if after[i].kind != RunKind::Hiragana {
            continue;
        }
        let (s, e, surface_start) = spans[i];
        let end = if e >= b {
            b
        } else if after
            .get(i + 1)
            .is_some_and(|n| n.kind == RunKind::Kanji && n.surface.chars().all(is_kanji))
        {
            // 漢字 run の頭だけをかなにした（`いったん君`）。
            e
        } else {
            continue;
        };
        if !(KANA_WORD_MIN_READING_CHARS..=KANA_WORD_MAX_READING_CHARS).contains(&(end - start)) {
            continue;
        }
        let tail: String = accepted_chars[surface_start + (end - s)..].iter().collect();
        if !has_kanji_or_katakana(&tail) {
            continue;
        }
        let word: String = r[start..end].iter().collect();
        if !words.contains(&word) {
            words.push(word);
        }
    }
    words
}

/// かな書きで覚えた語（`いったん`・`あと`）を、文中でもかな書きにする。
///
/// 第 1 候補の漢字 run の読みの頭が、学習でかな書きが一番前に居る読みなら:
///
/// - その区間がかな書きの候補が n-best にあれば繰り上げる。漢字 run の途中まで
///   （`一旦君` の `いったん`）の時は、自信度の差が小さい時だけ。
/// - 漢字 run 全体がその語（`後` = `あと`）なら、かなへ置き換えた候補を作って先頭に置く。
///
/// 元の第 1 候補は 2 番目に残る。置き換えた候補を断って元の候補を確定したら
/// （`LearnedRewrite`）、その読みに漢字を学習し、次からは置き換えない。
pub fn prefer_learned_kana(
    store: &DictStore,
    reading: &str,
    candidates: Vec<String>,
    confidence_gap: &dyn Fn(&str, &str) -> Option<f32>,
) -> (Vec<String>, Option<LearnedRewrite>) {
    let Some(first) = candidates.first().cloned() else {
        return (candidates, None);
    };
    let Some(runs) = align(reading, &first) else {
        return (candidates, None);
    };
    let r: Vec<char> = reading.chars().collect();
    let first_chars: Vec<char> = first.chars().collect();
    // 第 1 候補の表層への置き換え: (表層開始, 表層終了, 置き換え後)
    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    let mut declined: Vec<(String, String)> = Vec::new();
    let (mut a, mut x0) = (0usize, 0usize);
    for run in &runs {
        let b = a + run.reading.chars().count();
        let x1 = x0 + run.surface.chars().count();
        let (start, sx) = (a, x0);
        a = b;
        x0 = x1;
        if run.kind != RunKind::Kanji || !run.surface.chars().all(is_kanji) {
            continue;
        }
        let longest = (start + KANA_WORD_MAX_READING_CHARS).min(b);
        let Some(end) = (start + KANA_WORD_MIN_READING_CHARS..=longest)
            .rev()
            .find(|&end| prefers_kana(store, &r[start..end].iter().collect::<String>()))
        else {
            continue;
        };
        if end == b {
            // 漢字 run 全体がその語（`後` = `あと`）。その場でかなへ置き換える。
            edits.push((sx, x1, r[start..end].iter().collect()));
            declined.push((r[start..end].iter().collect(), run.surface.clone()));
            continue;
        }
        // 漢字 run の途中まで（`一旦君` の `いったん`）。区切りが分からないので、その run
        // だけが違う候補を n-best から探す。文の別の箇所まで違う候補（`タスケテ` →
        // `助け手`）は採らない。
        for cand in candidates.iter().skip(1) {
            if !kana_at(&r, cand, start, end) {
                continue;
            }
            let Some(cuts) = align(reading, cand).map(|rs| reading_cut_points(&rs, r.len())) else {
                continue;
            };
            let (Some(cx0), Some(cx1)) = (cuts[start], cuts[b]) else {
                continue;
            };
            let cand_chars: Vec<char> = cand.chars().collect();
            if cand_chars[..cx0] != first_chars[..sx] || cand_chars[cx1..] != first_chars[x1..] {
                continue;
            }
            if confidence_gap(&first, cand).is_some_and(|g| g <= KANA_WORD_MAX_CONFIDENCE_GAP) {
                edits.push((sx, x1, cand_chars[cx0..cx1].iter().collect()));
            }
            break;
        }
    }
    if edits.is_empty() {
        return (candidates, None);
    }
    let mut base = String::new();
    let mut pos = 0usize;
    for (sx, ex, text) in &edits {
        base.extend(&first_chars[pos..*sx]);
        base.push_str(text);
        pos = *ex;
    }
    base.extend(&first_chars[pos..]);
    tracing::info!(reading = %reading, from = %first, to = %base, "rescore: preferred learned kana");
    let mut out: Vec<String> = Vec::with_capacity(candidates.len() + 1);
    out.push(base);
    for c in candidates {
        if !out.contains(&c) {
            out.push(c);
        }
    }
    let rewrite = (!declined.is_empty()).then_some(LearnedRewrite {
        original: first,
        runs: declined,
    });
    (out, rewrite)
}

/// 語幹の一族として数える、語幹の読みより後ろ（送り仮名・活用語尾）の最大文字数。
/// `描く`=1、`描いた`=2、`描かない`=3、`描きました`=4。
const STEM_MAX_TAIL_CHARS: usize = 4;

/// 1 回の変換で 2 番目以降に足す、語幹違いの候補の最大数。
const STEM_MAX_OFFERS: usize = 2;

/// 送り仮名つきの形が辞書に載っているかを見るときの、辞書の引き数。
const STEM_DICT_LOOKUP_LIMIT: usize = 64;

/// 語幹の読み `stem_reading` で、`stem_kanji` と**同じ読みキーの下で選び分けた
/// ことのある**漢字を、最後に選んだ順で返す。
///
/// 戻り値は `(stem_kanji を最後に選んだ時刻, [(別の漢字, 最後に選んだ時刻)])`。
/// `かく → 書く / 描く` の両方を選んだことがあれば、`か`・`書` に対して `描` が返る。
/// 活用形はどれでもよく（`かいた → 描いた` も `描` の時刻に数える）、ここで活用形を
/// またいだ共有が起きる。読みが同じだけの別の動詞（`買う`）は、同じキーで
/// 選び分けたことが無いかぎり混ざらない。
fn stem_rivals(
    store: &DictStore,
    stem_reading: &str,
    stem_kanji: &str,
) -> Option<(u64, Vec<(String, u64)>)> {
    let mut by_key: HashMap<String, Vec<String>> = HashMap::new();
    let mut last: HashMap<String, u64> = HashMap::new();
    for (key, surface, at) in store.learn_entries_near(stem_reading, STEM_MAX_TAIL_CHARS) {
        let tail = &key[stem_reading.len()..];
        if !tail.chars().all(|c| classify(c) == RunKind::Hiragana) {
            continue;
        }
        let Some(kanji) = surface.strip_suffix(tail) else {
            continue;
        };
        if kanji.is_empty() || !kanji.chars().all(is_kanji) {
            continue;
        }
        let slot = last.entry(kanji.to_string()).or_insert(0);
        *slot = (*slot).max(at);
        by_key.entry(key).or_default().push(kanji.to_string());
    }
    let own = *last.get(stem_kanji)?;
    let mut rivals: Vec<(String, u64)> = Vec::new();
    for kanjis in by_key.values() {
        if !kanjis.iter().any(|k| k == stem_kanji) {
            continue;
        }
        for k in kanjis {
            if k != stem_kanji && !rivals.iter().any(|(r, _)| r == k) {
                rivals.push((k.clone(), last[k]));
            }
        }
    }
    if rivals.is_empty() {
        return None;
    }
    rivals.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    Some((own, rivals))
}

/// `offer_learned_stems` が出した語幹違いの候補 1 件。
#[derive(Clone, Debug, PartialEq)]
pub struct StemOffer {
    /// 語幹を入れ替えた文全体
    pub sentence: String,
    /// 入れ替えた区間の読み（語幹＋送り仮名 1 文字。`かき`）
    pub key: String,
    /// 入れ替え後の区間の表記（`描き`）
    pub surface: String,
}

/// 活用形をまたいで学習を共有し、同音の語幹（`書`/`描`）を選びやすくする。
///
/// 学習は読みの完全一致でしか引かれないので、`かく → 描く` を何度選んでも
/// `かき`・`かいた` には効かず、`描き直そう` は n-best の下位か、そもそも出ない。
/// そこで第 1 候補の「漢字＋送り仮名」ごとに、同じ語幹の読みで選び分けたことの
/// ある別の漢字（`stem_rivals`）を引き、入れ替えた文を作る。
///
/// - 入れ替えた文は **必ず 2 番目**に置く（n-best にあれば移し、無ければ足す）。
///   先頭は動かさないので、ライブ変換の preview は変わらない。
/// - `allow_promote` で、別の漢字のほうを**後に**選んでいて、入れ替えた文が n-best に
///   あり、LLM の自信度が僅差のときだけ先頭へ繰り上げる
///   （`promote_learned_inflection` と同じ条件。断られたら同じ経路で止まる）。
///
/// 送り仮名つきの形（`描き`）が辞書の `かき` に載っているものしか作らないので、
/// 活用の合わない入れ替え（`買き`）や、読みの割り戻しがずれた区間では何もしない。
pub fn offer_learned_stems(
    store: &DictStore,
    reading: &str,
    candidates: Vec<String>,
    confidence_gap: &dyn Fn(&str, &str) -> Option<f32>,
    allow_promote: bool,
) -> (Vec<String>, Vec<StemOffer>, Option<LearnedRewrite>) {
    let Some(first) = candidates.first().filter(|c| c.as_str() != reading).cloned() else {
        return (candidates, Vec::new(), None);
    };
    let Some(runs) = align(reading, &first) else {
        return (candidates, Vec::new(), None);
    };
    let first_chars: Vec<char> = first.chars().collect();
    // (入れ替えた文, 区間の読み, 入れ替え後の表記, 第 1 候補の表記, 別の漢字のほうが後か)
    let mut found: Vec<(StemOffer, String, bool)> = Vec::new();
    let mut spos = 0usize;
    for (i, run) in runs.iter().enumerate() {
        let start = spos;
        let run_len = run.surface.chars().count();
        spos += run_len;
        if found.len() >= STEM_MAX_OFFERS {
            break;
        }
        if run.kind != RunKind::Kanji || !run.surface.chars().all(is_kanji) {
            continue;
        }
        let Some(okuri) = runs
            .get(i + 1)
            .filter(|n| n.kind == RunKind::Hiragana)
            .and_then(|n| n.surface.chars().next())
        else {
            continue;
        };
        // 読み全体がその語なら merge 側の完全一致（辞書・学習）に任せる。
        if (start == 0 && run_len + 1 == first_chars.len())
            || INFLECTED_PARTICLE_TAILS.contains(&okuri)
        {
            continue;
        }
        let Some((own_at, rivals)) = stem_rivals(store, &run.reading, &run.surface) else {
            continue;
        };
        let key = format!("{}{}", run.reading, okuri);
        let llm_surface = format!("{}{}", run.surface, okuri);
        let mut known = store.lookup_dict(&key, STEM_DICT_LOOKUP_LIMIT);
        known.extend(store.lookup_user(&key));
        known.extend(store.lookup_user_low(&key));
        if !known.contains(&llm_surface) {
            continue;
        }
        for (kanji, at) in rivals {
            let surface = format!("{kanji}{okuri}");
            if !known.contains(&surface) {
                continue;
            }
            let mut sentence: String = first_chars[..start].iter().collect();
            sentence.push_str(&surface);
            sentence.extend(&first_chars[start + run_len + 1..]);
            found.push((
                StemOffer {
                    sentence,
                    key: key.clone(),
                    surface,
                },
                llm_surface.clone(),
                at > own_at,
            ));
            break;
        }
    }
    if found.is_empty() {
        return (candidates, Vec::new(), None);
    }

    let mut out = candidates;
    let mut rewrite = None;
    if allow_promote
        && let Some(n) = found.iter().position(|(offer, _, newer)| {
            *newer
                && out.contains(&offer.sentence)
                && confidence_gap(&first, &offer.sentence)
                    .is_some_and(|g| g <= INFLECTED_MAX_CONFIDENCE_GAP)
        })
    {
        let (offer, llm_surface, _) = found.remove(n);
        out.retain(|c| *c != offer.sentence);
        tracing::info!(
            reading = %reading,
            promoted = %offer.sentence,
            key = %offer.key,
            "rescore: promoted learned stem"
        );
        rewrite = Some(LearnedRewrite {
            original: first.clone(),
            runs: vec![(offer.key, llm_surface)],
        });
        out.insert(0, offer.sentence);
    }
    // 先頭（繰り上げたならその次の、元の第 1 候補）の直後に並べる。
    let base = out.iter().position(|c| *c == first).unwrap_or(0) + 1;
    let mut offers: Vec<StemOffer> = Vec::new();
    for (offer, _, _) in found {
        out.retain(|c| *c != offer.sentence);
        out.insert((base + offers.len()).min(out.len()), offer.sentence.clone());
        offers.push(offer);
    }
    tracing::debug!(reading = %reading, offers = ?offers, "rescore: offered learned stems");
    (out, offers, rewrite)
}

/// 長文の第 1 候補を学習表記で**書き換える**ための、読みの最小文字数。2 文字の読み
/// （`いま`・`にち`・`えん`）は同音異義が多く、文脈を無視して塗り替えると壊す。
const LEARNED_RUN_MIN_READING_CHARS: usize = 3;

/// 長文の第 1 候補を学習表記で**書き換える**ための、減衰済み確定回数の下限。
/// 「1 回選んだだけ」の語を文中の同音語すべてに波及させないための閾値。
const LEARNED_RUN_MIN_FREQ: f64 = 3.0;

/// 第 1 候補は変えずに、学習表記へ差し替えた候補を **2 番目に足す** ための下限。
///
/// 文中で出ないのはむしろ 2 文字の短い語（`ほお`→`頬`、`かわ`→`河`、`はい`→`牌`、
/// `まい`→`枚`）で、そのたびに単独で変換し直す必要があった。学習履歴は読み全体の
/// 完全一致で記録されるので、`ほお` の学習がある＝その読みを単独で変換して選んだ、
/// という明示の意思表示になる。そこで 1 回（減衰込みで直近 1 か月に 1 回＝半減期
/// 30 日）選んだ語から、Space をもう 1 回押せば届く位置に出す。
///
/// 第 1 候補を書き換えないのは、実ログ 1,624 文で試すと 2 文字の読みは誤爆が
/// 多かったため（`週と同じ`→`集と…`、`以上`/`異常` の取り違え等）。ライブ変換の
/// 表示と Space 1 回目の結果は変わらない。1 文字（`は`→`葉`）は偶然一致が多すぎる
/// ので除く。
const LEARNED_SOFT_MIN_READING_CHARS: usize = 2;
const LEARNED_SOFT_MIN_FREQ: f64 = 0.5;

/// 2 番目に足す差し替えを許す、直後のひらがなの先頭文字（助詞・助動詞の頭）。
///
/// 漢字 run の直後が活用語尾だと、その run は語幹であって単独の語ではない。
/// 実ログでは `入って`→`牌って`、`含んで`→`服んで`、`同じ`→`オナじ`、
/// `話しかけ`→`花しかけ`、`可愛い`→`河い` がこれで出た。助詞で切れている
/// ときだけ差し替える。
const SOFT_FOLLOWING_HEADS: &[char] = &[
    'が', 'を', 'に', 'は', 'の', 'で', 'と', 'も', 'へ', 'や', 'か', 'ね', 'よ', 'だ', 'ご',
];

/// 漢字かカタカナを含むか。学習表記が記号（`かっこ` → `「」`、`みぎ` → `→`）や
/// ひらがな・英字だけのときは、文中の語を置き換えない。
fn has_kanji_or_katakana(s: &str) -> bool {
    s.chars()
        .any(|c| matches!(c, 'ァ'..='ヶ' | '一'..='鿿' | '㐀'..='䶿' | '々'))
}

/// 端がかなの区間でも、選び直し語を差し替えてよいか。
///
/// LLM は語の頭をかな 1 文字にして残りを別の語にすることがある
/// （`しじぶん` → `し｜自分`、2026-11-09 実ログ。`指示文` を何度選び直して学習しても
/// 端がかなのガードで一度も差し替わらなかった）。助詞を巻き込む誤爆（`は｜飛` → `鳩`）と
/// 分けるため、読み 4 文字以上・かなは端の 1 文字だけ・その 1 文字が助詞でない時に限る。
fn kana_edge_split_ok(span: &[char], reading_chars: usize) -> bool {
    const PARTICLES: &[char] = &[
        'は', 'が', 'を', 'に', 'で', 'と', 'も', 'の', 'へ', 'や', 'か', 'ね', 'よ', 'な',
    ];
    if reading_chars < 4 || span.len() < 2 {
        return false;
    }
    let kana: Vec<usize> = (0..span.len())
        .filter(|&i| classify(span[i]) == RunKind::Hiragana)
        .collect();
    let [i] = kana[..] else {
        return false;
    };
    (i == 0 || i == span.len() - 1) && !PARTICLES.contains(&span[i])
}

/// 学習表記への差し替えの強さ。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Strength {
    /// 第 1 候補を書き換える。
    Strong,
    /// 第 1 候補は残し、差し替えた候補を 2 番目に足す。
    Soft,
}

/// run の前後が、語の切れ目として差し替えてよい形か（Soft 用）。
fn soft_boundary_ok(prev: Option<&AlignedRun>, next: Option<&AlignedRun>) -> bool {
    // 直前が接頭辞 `お`・`ご`（`お腹`・`ご飯`）なら語の途中。
    if let Some(p) = prev
        && p.kind == RunKind::Hiragana
        && p.surface.ends_with(['お', 'ご'])
    {
        return false;
    }
    match next {
        None => true,
        Some(n) if n.kind == RunKind::Hiragana => n
            .surface
            .chars()
            .next()
            .is_some_and(|c| SOFT_FOLLOWING_HEADS.contains(&c)),
        Some(_) => true,
    }
}

/// 表層 run 1 つを学習表記へ置き換えるべきなら、その表記と強さを返す。
fn learned_replacement(
    store: &DictStore,
    run: &AlignedRun,
    prev: Option<&AlignedRun>,
    next: Option<&AlignedRun>,
) -> Option<(String, Strength)> {
    if !matches!(run.kind, RunKind::Kanji | RunKind::Katakana) {
        return None;
    }
    let reading_chars = run.reading.chars().count();
    if reading_chars < LEARNED_SOFT_MIN_READING_CHARS {
        return None;
    }
    let learned = store.lookup_learn(&run.reading);
    let top = learned.first()?;
    // LLM と同じ表記を一度でも選んでいるなら、文脈で使い分けている語。触らない。
    if learned.iter().any(|s| s == &run.surface) {
        return None;
    }
    if store
        .lookup_user(&run.reading)
        .iter()
        .any(|s| s == &run.surface)
    {
        return None;
    }
    if !has_kanji_or_katakana(top) {
        return None;
    }
    let freq = store.learn_freq(&run.reading, top);
    if reading_chars >= LEARNED_RUN_MIN_READING_CHARS && freq >= LEARNED_RUN_MIN_FREQ {
        return Some((top.clone(), Strength::Strong));
    }
    if freq >= LEARNED_SOFT_MIN_FREQ && soft_boundary_ok(prev, next) {
        return Some((top.clone(), Strength::Soft));
    }
    None
}

/// 学習語を、長文の候補の途中にも効かせる。
///
/// 学習履歴も辞書と同じく読み全体の完全一致でしか引かれないので、
/// `みかん → 美柑` を何十回確定していても、`みかんのへやのはいけい` と伸びた
/// 瞬間に効かなくなる。`promote_dict_agreeing` は n-best の中から選び直すだけ
/// なので、LLM が `美柑` を一度も出さなければ救えない。
///
/// そこで第 1 候補を読みへ割り戻し、漢字・カタカナ run の読みが学習キーと一致し、
/// かつ LLM とは別の表記を選んでいるなら、その run を学習表記へ差し替える。
///
/// - 何度も選んでいる長い語（`Strength::Strong`）は、差し替えた候補を
///   **先頭に足す**。元の第 1 候補は 2 番目に残るので 1 打鍵で戻せる。
/// - 短い語や選んだ回数が少ない語（`Strength::Soft`）は、第 1 候補は変えず、
///   差し替えた候補を **2 番目に足す**。
///
/// 先頭を書き換えたのに断られたら（元の候補が確定されたら）、その読みでは LLM の
/// 表記も使うと学習させる。次からは `learned_replacement` の「LLM と同じ表記を
/// 選んだことがある」で止まる（`しんちょう → 身長` を覚えていても、文中の `慎重`
/// を塗り替え続けないため）。2 番目に足しただけの差し替えは、元の候補の確定を
/// 「断った」とは見なさない（見ずに Space 1 回で確定しただけかもしれない）ので、
/// `LearnedRewrite` には入れない。
///
/// 候補が 0 件のときは何もしない（件数が増えるのは実候補がある時だけ）。
pub fn apply_learned_runs(
    store: &DictStore,
    reading: &str,
    candidates: Vec<String>,
) -> (Vec<String>, Option<LearnedRewrite>) {
    let Some(first) = candidates.first().cloned() else {
        return (candidates, None);
    };
    let Some(runs) = align(reading, &first) else {
        return (candidates, None);
    };
    if runs.len() < 2 {
        // 読み全体が 1 run なら完全一致の学習が merge 側で効く。
        return (candidates, None);
    }

    let mut strong_runs: Vec<(String, String)> = Vec::new();
    let mut any_soft = false;
    // Strong だけを差し替えた表記と、Soft も含めて差し替えた表記。
    let mut strong_text = String::new();
    let mut soft_text = String::new();
    for (i, run) in runs.iter().enumerate() {
        let prev = i.checked_sub(1).map(|j| &runs[j]);
        let next = runs.get(i + 1);
        match learned_replacement(store, run, prev, next) {
            Some((s, Strength::Strong)) => {
                strong_text.push_str(&s);
                soft_text.push_str(&s);
                strong_runs.push((run.reading.clone(), run.surface.clone()));
            }
            Some((s, Strength::Soft)) => {
                strong_text.push_str(&run.surface);
                soft_text.push_str(&s);
                any_soft = true;
            }
            None => {
                strong_text.push_str(&run.surface);
                soft_text.push_str(&run.surface);
            }
        }
    }
    if strong_runs.is_empty() && !any_soft {
        return (candidates, None);
    }

    tracing::info!(
        reading = %reading,
        from = %first,
        strong = %strong_text,
        soft = %soft_text,
        "rescore: applied learned runs"
    );
    let rewrite = (!strong_runs.is_empty()).then(|| LearnedRewrite {
        original: first,
        runs: strong_runs,
    });

    let mut out: Vec<String> = Vec::with_capacity(candidates.len() + 2);
    let mut push = |c: String| {
        if !out.contains(&c) {
            out.push(c);
        }
    };
    let mut rest = candidates.into_iter();
    if rewrite.is_some() {
        push(strong_text);
    } else if let Some(c) = rest.next() {
        push(c);
    }
    if any_soft {
        push(soft_text);
    }
    for c in rest {
        push(c);
    }
    (out, rewrite)
}

/// 文中の登録語を差し替える対象にする、読みの最小・最大文字数。
///
/// 短い読みは別の語の並びに偶然現れやすい（`きょうか`・`はいてい`）。5 文字以上の
/// 登録語は固有名詞がほとんどで、文中に偶然現れることはまず無い。
const USER_WORD_MIN_READING_CHARS: usize = 5;
const USER_WORD_MAX_READING_CHARS: usize = 24;

/// LLM の表記が一般語かどうかを MOZC 辞書で確かめるときの候補上限。
const USER_WORD_DICT_LOOKUP_LIMIT: usize = 256;

/// 読みの文字位置 → 表層の文字位置。その位置で表層を切れないときは `None`。
///
/// かな・英数の run は 1 文字ずつ対応するので途中でも切れる。漢字 run は読みの
/// 内訳が分からないので両端でしか切れない。
fn reading_cut_points(runs: &[AlignedRun], reading_chars: usize) -> Vec<Option<usize>> {
    let mut cuts: Vec<Option<usize>> = vec![None; reading_chars + 1];
    let (mut rpos, mut spos) = (0usize, 0usize);
    for run in runs {
        let rn = run.reading.chars().count();
        let sn = run.surface.chars().count();
        cuts[rpos] = Some(spos);
        if run.kind != RunKind::Kanji && rn == sn {
            for k in 1..rn {
                cuts[rpos + k] = Some(spos + k);
            }
        }
        rpos += rn;
        spos += sn;
    }
    cuts[rpos] = Some(spos);
    cuts
}

/// 表層の文字位置 `p` がカタカナ run の内側（両端を除く）にあるか。
fn inside_katakana_run(runs: &[AlignedRun], run_starts: &[usize], p: usize) -> bool {
    runs.iter().zip(run_starts).any(|(run, &start)| {
        run.kind == RunKind::Katakana && start < p && p < start + run.surface.chars().count()
    })
}

/// ユーザー辞書の登録語を、長文の候補の途中にも効かせる。
///
/// `apply_learned_runs` は表層の run 1 つぶんしか見ないので、LLM が登録語を
/// 複数の run に割って出すと拾えない。`はいていじゃんそう → 海底雀荘` を登録して
/// いても、文中では `ハイテイ雀荘`（カタカナ＋漢字）や `履いていじゃんそう`
/// （漢字＋かな）になり、どの run の読みも登録語と一致しない。
///
/// そこで読みの側から登録語を探し、その区間に当たる表層を登録表記へ差し替えた
/// 候補を **先頭に足す**。元の第 1 候補は 2 番目に残る。断られたら
/// （元の候補が確定されたら）`LearnedRewrite` 経由でその読みに LLM の表記を
/// 学習し、次からは差し替えない。
///
/// 候補が 0 件のときは何もしない。読み全体が登録語なら merge 側の完全一致に任せる。
pub fn apply_user_words(
    store: &DictStore,
    reading: &str,
    candidates: Vec<String>,
) -> (Vec<String>, Option<LearnedRewrite>) {
    apply_words(store, reading, candidates, false)
}

/// 一度選び直した短い学習語を、読み側から探して適用する。
pub fn apply_split_words(
    store: &DictStore,
    reading: &str,
    candidates: Vec<String>,
) -> (Vec<String>, Option<LearnedRewrite>) {
    apply_words(store, reading, candidates, true)
}

fn apply_words(
    store: &DictStore,
    reading: &str,
    candidates: Vec<String>,
    split: bool,
) -> (Vec<String>, Option<LearnedRewrite>) {
    let Some(first) = candidates.first().cloned() else {
        return (candidates, None);
    };
    let reading_chars: Vec<char> = reading.chars().collect();
    let n = reading_chars.len();
    let mut hits = if split {
        let mut hits = Vec::new();
        for start in 0..n {
            for end in start + 2..=(start + 10).min(n) {
                let key: String = reading_chars[start..end].iter().collect();
                let words = store.lookup_learn(&key);
                if !words.is_empty() {
                    hits.push((start, end, words));
                }
            }
        }
        hits
    } else {
        store.user_words_within(
            reading,
            USER_WORD_MIN_READING_CHARS,
            USER_WORD_MAX_READING_CHARS,
        )
    };
    hits.retain(|(start, end, _)| split || end - start < n);
    if hits.is_empty() {
        return (candidates, None);
    }
    let Some(runs) = align(reading, &first) else {
        return (candidates, None);
    };
    let cuts = reading_cut_points(&runs, n);
    let surface_chars: Vec<char> = first.chars().collect();
    let run_starts: Vec<usize> = runs
        .iter()
        .scan(0usize, |pos, run| {
            let start = *pos;
            *pos += run.surface.chars().count();
            Some(start)
        })
        .collect();

    // 長い登録語を優先し、重なる区間は捨てる。
    hits.sort_by_key(|(start, end, _)| (std::cmp::Reverse(end - start), *start));
    let mut picked: Vec<(usize, usize, usize, usize, String)> = Vec::new();
    for (start, end, surfaces) in hits {
        if picked.iter().any(|p| start < p.1 && p.0 < end) {
            continue;
        }
        let (Some(s), Some(e)) = (cuts[start], cuts[end]) else {
            continue;
        };
        // カタカナ run は 1 語なので途中では切らない。`との → 殿` を覚えていると、
        // LLM が正しく出した `コンセントの` の `ト｜の` を差し替えて `コンセン殿` に
        // していた（2026-10-21 実ログ。`トラックパッ殿`・`エージェン殿` も同じ）。
        if [s, e].iter().any(|&p| inside_katakana_run(&runs, &run_starts, p)) {
            continue;
        }
        // 学習語の区間の端がかなだと、助詞・送り仮名を巻き込んで隣の語を割る
        // （`は｜飛` → `鳩`、`か｜食っ`）。LLM が割った語（`右｜は｜字`）は端が漢字。
        if split
            && [s, e - 1]
                .iter()
                .any(|&p| classify(surface_chars[p]) == RunKind::Hiragana)
            && !kana_edge_split_ok(&surface_chars[s..e], end - start)
        {
            continue;
        }
        // 学習語は短い読みが多く、1 つの run に収まる区間（`入って` の `はい`）まで
        // 差し替えると学習済みの同音語で塗り替えてしまう（`牌って`）。run 1 つぶんは
        // `apply_learned_runs` の担当なので、ここでは LLM が区間を複数の run に
        // 割って出したときだけ扱う（`右｜は｜字` → `右端`）。
        if split && !run_starts.iter().any(|&p| s < p && p < e) {
            continue;
        }
        let span_reading: String = reading_chars[start..end].iter().collect();
        let span_surface: String = surface_chars[s..e].iter().collect();
        let learned = store.lookup_learn(&span_reading);
        // 登録表記のどれか、または自分で選んだことのある表記なら触らない。
        if surfaces.contains(&span_surface) || learned.contains(&span_surface) {
            continue;
        }
        // LLM がその読みの一般語を 1 語で出しているなら同音異義。登録語で塗り替えない
        // （`とうじょう → 東條` を登録していても、文中の `登場` はそのまま）。
        // 差し替えるのは、登録語がばらばらに割れて出たときだけ。
        if store
            .lookup_dict(&span_reading, USER_WORD_DICT_LOOKUP_LIMIT)
            .contains(&span_surface)
        {
            continue;
        }
        // 登録表記が複数あるときは、よく選んでいるものを使う。
        let word = learned
            .iter()
            .find(|l| surfaces.contains(l))
            .unwrap_or(&surfaces[0]);
        if !has_kanji_or_katakana(word) {
            continue;
        }
        picked.push((start, end, s, e, word.clone()));
    }
    if picked.is_empty() {
        return (candidates, None);
    }

    picked.sort_by_key(|p| p.2);
    let mut rewritten = String::new();
    let mut declined: Vec<(String, String)> = Vec::new();
    let mut pos = 0usize;
    for (start, end, s, e, word) in &picked {
        rewritten.extend(&surface_chars[pos..*s]);
        rewritten.push_str(word);
        declined.push((
            reading_chars[*start..*end].iter().collect(),
            surface_chars[*s..*e].iter().collect(),
        ));
        pos = *e;
    }
    rewritten.extend(&surface_chars[pos..]);

    tracing::info!(
        reading = %reading,
        from = %first,
        to = %rewritten,
        "rescore: applied user words"
    );
    let mut out: Vec<String> = Vec::with_capacity(candidates.len() + 1);
    out.push(rewritten);
    for c in candidates {
        if !out.contains(&c) {
            out.push(c);
        }
    }
    (
        out,
        Some(LearnedRewrite {
            original: first,
            runs: declined,
        }),
    )
}

/// `apply_learned_runs` が差し替えた内容。`original` が確定されたら、
/// `runs` の `(読み, LLM の表記)` を学習して次から差し替えないようにする。
#[derive(Clone, Debug, PartialEq)]
pub struct LearnedRewrite {
    pub original: String,
    pub runs: Vec<(String, String)>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn aligned(reading: &str, surface: &str) -> Option<Vec<(String, String)>> {
        align(reading, surface).map(|runs| {
            runs.into_iter()
                .map(|r| (r.reading, r.surface))
                .collect::<Vec<_>>()
        })
    }

    fn write_single_dict(path: &std::path::Path, reading: &str, surface: &str) {
        let mut data = b"RKND".to_vec();
        for n in [1u32, 1, 1, 0] {
            data.extend(n.to_le_bytes());
        }
        data.extend((reading.len() as u16).to_le_bytes());
        data.extend(0u32.to_le_bytes());
        data.extend(1u16.to_le_bytes());
        data.extend(reading.as_bytes());
        data.extend(0u32.to_le_bytes());
        data.extend((surface.len() as u16).to_le_bytes());
        data.extend(100u16.to_le_bytes());
        data.extend(surface.as_bytes());
        std::fs::write(path, data).unwrap();
    }

    #[test]
    fn unvoiced_dictionary_fallback_is_discounted() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.dict");
        write_single_dict(&path, "みぎはし", "右端");
        let store = DictStore::load(None, Some(&path), None).unwrap();
        assert_eq!(run_weight(&store, "みぎはし", "右端"), Some(WEIGHT_DICT));
        assert_eq!(
            run_weight(&store, "みぎはじ", "右端"),
            Some(WEIGHT_DICT * 0.9)
        );
        assert!(
            piece_surfaces(&store, "みぎはじ")
                .contains(&("右端".chars().collect(), WEIGHT_DICT * 0.9))
        );
    }

    #[test]
    fn learns_and_rewrites_split_word_once() {
        let words = corrected_words(
            "みぎはじはさすがにいちどでへんかんしてほしい",
            "右は字はさすがに一度で変換してほしい",
            "右端はさすがに一度で変換してほしい",
        );
        assert_eq!(
            words,
            vec![("みぎはじ".into(), "右端".into(), "右は字".into())]
        );
        let (_dir, store) = store_with_user_entries("");
        store.learn_force(&words[0].0, &words[0].1);
        let original = "右は字に寄せる".to_string();
        let (got, rewrite) = apply_split_words(&store, "みぎはじによせる", vec![original.clone()]);
        assert_eq!(got, vec!["右端に寄せる".to_string(), original.clone()]);
        let rewrite = rewrite.unwrap();
        assert_eq!(rewrite.original, original);
        for (r, s) in rewrite.runs {
            store.learn_force(&r, &s);
        }
        let (got, rewrite) = apply_split_words(&store, "みぎはじによせる", vec![original.clone()]);
        assert_eq!(got, vec![original]);
        assert!(rewrite.is_none());
        let (got, rewrite) = apply_split_words(&store, "みぎはじによせる", vec![]);
        assert!(got.is_empty());
        assert!(rewrite.is_none());
    }

    #[test]
    fn learns_kana_rewrite_of_kanji_word() {
        // 実ログ（2026-10-26）: `一旦君に任せ…` を `いったん君に任せ…` へ選び直した。
        assert_eq!(
            corrected_kana_words(
                "いったんきみにまかせちゃっていいんだろうか",
                "一旦君に任せちゃっていいんだろうか",
                "いったん君に任せちゃっていいんだろうか",
            ),
            vec!["いったん".to_string()]
        );
        assert_eq!(
            corrected_kana_words("そのあとしゅうせいする", "その後修正する", "そのあと修正する"),
            vec!["あと".to_string()]
        );
        // 後ろが生のかなのまま確定した文（変換が追いついていない）は覚えない。
        assert!(corrected_kana_words("あとですこし", "後で少し", "あとですこし").is_empty());
        // 漢字のままなら何も覚えない。
        assert!(corrected_kana_words("あとですこし", "後で少し", "後で少し").is_empty());
    }

    #[test]
    fn prefers_learned_kana_inside_sentence() {
        let (_dir, store) = store_with_user_entries("");
        store.learn_force("あと", "あと");
        store.learn_force("いったん", "いったん");
        let no_gap = |_: &str, _: &str| None;
        // 漢字 run 全体なら n-best に無くても作る。断られたら漢字を学習して止まる。
        let original = "あと、後で総集編を出す".to_string();
        let (got, rewrite) = prefer_learned_kana(
            &store,
            "あと、あとでそうしゅうへんをだす",
            vec![original.clone()],
            &no_gap,
        );
        assert_eq!(got, vec!["あと、あとで総集編を出す".to_string(), original.clone()]);
        let rewrite = rewrite.unwrap();
        assert_eq!(rewrite.runs, vec![("あと".to_string(), "後".to_string())]);
        // 漢字 run の途中まで（`一旦君`）は n-best から、僅差の時だけ繰り上げる。
        let cands = vec![
            "一旦君に任せる".to_string(),
            "いったん君に任せる".to_string(),
        ];
        let small_gap = |_: &str, _: &str| Some(0.01);
        let (got, _) =
            prefer_learned_kana(&store, "いったんきみにまかせる", cands.clone(), &small_gap);
        assert_eq!(got[0], "いったん君に任せる");
        let (got, _) = prefer_learned_kana(&store, "いったんきみにまかせる", cands.clone(), &no_gap);
        assert_eq!(got, cands);
        // 文の別の箇所まで違う候補は採らない（実ログ: `タスケテ` → `助け手` になった）。
        let cands = vec![
            "タスケテを一旦作り".to_string(),
            "助け手をいったん作り".to_string(),
        ];
        let (got, _) =
            prefer_learned_kana(&store, "たすけてをいったんつくり", cands.clone(), &small_gap);
        assert_eq!(got, cands);
        // かな書きを学習していない読み（`あとち`→`跡地`）は触らない。`あと` の頭一致でも
        // n-best にかな版が無ければ作らない（漢字 run の途中では切らない）。
        let cands = vec!["跡地に建てる".to_string()];
        let (got, rewrite) = prefer_learned_kana(&store, "あとちにたてる", cands.clone(), &small_gap);
        assert_eq!(got, cands);
        assert!(rewrite.is_none());
        // 漢字を一番前に学習している読みは触らない。
        store.forget("あと", "あと");
        let (got, _) = prefer_learned_kana(
            &store,
            "あと、あとでそうしゅうへんをだす",
            vec![original.clone()],
            &no_gap,
        );
        assert_eq!(got, vec![original]);
        let (got, rewrite) = prefer_learned_kana(&store, "あと", vec![], &no_gap);
        assert!(got.is_empty() && rewrite.is_none());
    }

    #[test]
    fn split_word_does_not_cut_inside_katakana_run() {
        // 実ログ（2026-10-21）: `との → 殿` の学習で `コンセントの` が `コンセン殿` になった。
        let (_dir, store) = store_with_user_entries("");
        store.learn_force("との", "殿");
        store.learn_force("どの", "殿");
        for (reading, cand) in [
            ("ますたーこんせんとのでんげん", "マスターコンセントの電源"),
            ("とらっくぱっどのかんしょく", "トラックパッドの感触"),
        ] {
            let cands = vec![cand.to_string()];
            let (got, rewrite) = apply_split_words(&store, reading, cands.clone());
            assert_eq!(got, cands);
            assert!(rewrite.is_none());
        }
        // 端がかなの区間（助詞を巻き込む）も差し替えない。
        store.learn_force("はと", "鳩");
        let cands = vec!["鳥は飛んだ".to_string()];
        let (got, rewrite) = apply_split_words(&store, "とりはとんだ", cands.clone());
        assert_eq!(got, cands);
        assert!(rewrite.is_none());
        // 端が助詞の 4 文字以上も差し替えない。
        store.learn_force("にほんご", "日本語");
        let cands = vec!["父に本後で".to_string()];
        let (got, _) = apply_split_words(&store, "ちちにほんごで", cands.clone());
        assert_eq!(got, cands);
    }

    #[test]
    fn split_word_rewrites_kana_headed_split() {
        // 実ログ（2026-11-09）: `指示文` を何度学習しても文中は `し自分` のままだった。
        let (_dir, store) = store_with_user_entries("");
        store.learn_force("しじぶん", "指示文");
        let original = "チャットに貼れるし自分を出してくれればいい".to_string();
        let (got, rewrite) = apply_split_words(
            &store,
            "ちゃっとにはれるしじぶんをだしてくれればいい",
            vec![original.clone()],
        );
        assert_eq!(
            got,
            vec![
                "チャットに貼れる指示文を出してくれればいい".to_string(),
                original.clone()
            ]
        );
        // 断ったら覚えて、次からは差し替えない。
        for (r, s) in rewrite.unwrap().runs {
            store.learn_force(&r, &s);
        }
        let (got, _) = apply_split_words(
            &store,
            "ちゃっとにはれるしじぶんをだしてくれればいい",
            vec![original.clone()],
        );
        assert_eq!(got, vec![original]);
    }

    #[test]
    fn prefers_kana_dono_at_reading_head() {
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert_eq!(
            prefer_kana_dono_head("どのそしきに", s(&["殿組織に", "どの組織に"])),
            s(&["どの組織に", "殿組織に"])
        );
        assert_eq!(
            prefer_kana_dono_head("どのそしき", s(&["殿組織"])),
            s(&["どの組織", "殿組織"])
        );
        // `との`・文中・空は触らない。
        let tono = s(&["殿様が"]);
        assert_eq!(prefer_kana_dono_head("とのさまが", tono.clone()), tono);
        let mid = s(&["田中殿に"]);
        assert_eq!(prefer_kana_dono_head("たなかどのに", mid.clone()), mid);
        assert!(prefer_kana_dono_head("どの", vec![]).is_empty());
    }

    #[test]
    fn split_word_leaves_single_run_spans_alone() {
        // 2 文字の学習語でも、LLM が 1 つの run で出した区間は塗り替えない（`牌って`）。
        let (_dir, store) = store_with_user_entries("");
        store.learn_force("はい", "牌");
        let cands = vec!["入っている".to_string()];
        let (got, rewrite) = apply_split_words(&store, "はいっている", cands.clone());
        assert_eq!(got, cands);
        assert!(rewrite.is_none());
    }

    #[test]
    fn split_word_guards_dictionary_homophones() {
        let dir = tempfile::tempdir().unwrap();
        let dict = dir.path().join("test.dict");
        write_single_dict(&dict, "とうじょう", "登場");
        let store = DictStore::load(None, Some(&dict), None).unwrap();
        store.learn_force("とうじょう", "東條");
        let cands = vec!["登場する".to_string()];
        let (got, rewrite) = apply_split_words(&store, "とうじょうする", cands.clone());
        assert_eq!(got, cands);
        assert!(rewrite.is_none());
    }

    #[test]
    fn split_word_block_alignment_and_conservative_boundaries() {
        assert_eq!(
            surface_for_reading(
                "これはみぎはじによせる",
                "これは右端に寄せる",
                "みぎはじによせる"
            ),
            Some("右端に寄せる".into())
        );
        assert!(surface_for_reading("みぎはじとみぎはじ", "右端と右端", "みぎはじ").is_none());
        assert!(corrected_words("きごう", "きごう", "！？").is_empty());
        assert!(corrected_words("みぎはじ", "右端", "右端").is_empty());
        // 活用語尾の前の語幹は覚えない（`そろ → 揃` を学習すると `ソロ` を塗る）
        assert!(corrected_words("そろえる", "ソロえる", "揃える").is_empty());
    }

    /// 打鍵途中の控え（読みの前半）と突き合わせても、語の切れ端を覚えない。
    /// 2026-10-16 の実機で `もと→求`・`おも→思`・`せっしょ→セッショ` を覚えていた。
    #[test]
    fn split_word_uses_whole_sentence_boundaries() {
        assert!(corrected_words_in("もとめる", "求める", "もと", "元").is_empty());
        assert!(corrected_words_in("おもって", "思って", "おも", "おも").is_empty());
        assert!(corrected_words_in("せっしょんを", "セッションを", "せっしょ", "せっしょ").is_empty());
        let full = "みぎはじはさすがにいちどでへんかんしてほしい";
        let accepted = "右端はさすがに一度で変換してほしい";
        let want = vec![("みぎはじ".to_string(), "右端".to_string(), "右はじ".to_string())];
        assert_eq!(corrected_words_in(full, accepted, "みぎはじ", "右はじ"), want);
        assert_eq!(
            corrected_words_in(full, accepted, full, "右は字はさすがに一度で変換してほしい"),
            vec![("みぎはじ".to_string(), "右端".to_string(), "右は字".to_string())]
        );
        assert_eq!(
            corrected_words_in(
                "いったん、ちなみのかおをみぎはじによせてみる",
                "いったん、千波の顔を右端に寄せてみる",
                "みぎはじに",
                "右は字に"
            ),
            vec![("みぎはじ".to_string(), "右端".to_string(), "右は字".to_string())]
        );
        assert_eq!(unvoiced_readings("みぎはじ"), vec!["みきはじ", "みぎはし"]);
        assert!(unvoiced_readings("ばぱ").is_empty());
    }

    #[test]
    fn aligns_kanji_runs_between_anchors() {
        let got = aligned("しじぶんもそんなにこまかくない", "指示文もそんなに細かくない").unwrap();
        assert_eq!(
            got,
            vec![
                ("しじぶん".to_string(), "指示文".to_string()),
                ("もそんなに".to_string(), "もそんなに".to_string()),
                ("こま".to_string(), "細".to_string()),
                ("かくない".to_string(), "かくない".to_string()),
            ]
        );
    }

    #[test]
    fn aligns_katakana_run_by_hiragana_form() {
        let got = aligned("れーるがんいますぐ", "レールガン今すぐ").unwrap();
        assert_eq!(
            got,
            vec![
                ("れーるがん".to_string(), "レールガン".to_string()),
                ("いま".to_string(), "今".to_string()),
                ("すぐ".to_string(), "すぐ".to_string()),
            ]
        );
    }

    #[test]
    fn refuses_alignment_when_anchor_missing() {
        // 読みに無いひらがなを LLM が出した場合は割らない。
        assert!(aligned("とうきょうへ", "東京から").is_none());
    }

    #[test]
    fn refuses_alignment_when_surface_longer_than_reading() {
        // 予測候補は読みより長い表層を返す。スライス外を触らずに割れないと答える。
        assert!(aligned("あい", "あいうえおかきくけこ").is_none());
    }

    fn store_with_user_entries(entries: &str) -> (tempfile::TempDir, DictStore) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("user_dict.toml");
        fs::write(&path, entries).unwrap();
        let store = DictStore::load(Some(&path), None, None).unwrap();
        (dir, store)
    }

    #[test]
    fn promotes_candidate_matching_user_dict() {
        let (_dir, store) = store_with_user_entries(
            r#"
[[entries]]
reading = "しじぶん"
surfaces = ["指示文"]
"#,
        );
        let reading = "しじぶんもそんなにこまかくない";
        let cands = vec![
            "指示分もそんなに細かくない".to_string(),
            "指示文もそんなに細かくない".to_string(),
        ];
        let got = promote_dict_agreeing(&store, reading, cands, 12, 24.0);
        assert_eq!(got[0], "指示文もそんなに細かくない");
        assert_eq!(got.len(), 2);
    }

    #[test]
    fn keeps_llm_order_for_short_reading() {
        let (_dir, store) = store_with_user_entries(
            r#"
[[entries]]
reading = "しじぶん"
surfaces = ["指示文"]
"#,
        );
        let cands = vec!["指示分".to_string(), "指示文".to_string()];
        // 短い読みは辞書が完全一致で効くので、この経路は触らない。
        let got = promote_dict_agreeing(&store, "しじぶん", cands.clone(), 12, 24.0);
        assert_eq!(got, cands);
    }

    #[test]
    fn keeps_llm_order_without_dict_evidence() {
        let (_dir, store) = store_with_user_entries("");
        let cands = vec![
            "あああああああああああああ".to_string(),
            "いいいいいいいいいいいい".to_string(),
        ];
        let got = promote_dict_agreeing(&store, "あああああああああああああ", cands.clone(), 12, 24.0);
        assert_eq!(got, cands);
    }

    #[test]
    fn prefers_longer_dictionary_word_over_partial_conversion() {
        let (_dir, store) = store_with_user_entries(
            r#"
[[entries]]
reading = "しじぶん"
surfaces = ["指示文"]

[[entries]]
reading = "しじ"
surfaces = ["指示"]
"#,
        );
        let reading = "しじぶんをかくにんする";
        // 後半をかなで残した候補も「指示」だけは辞書に一致するが、
        // 読み長の二乗で効かせているので語全体を当てたほうが高い。
        let partial = dict_agreement_score(&store, reading, "指示ぶんをかくにんする").unwrap();
        let whole = dict_agreement_score(&store, reading, "指示文をかくにんする").unwrap();
        assert!(whole > partial, "whole={whole} should beat partial={partial}");
    }

    #[test]
    fn scores_kanji_compound_by_its_dictionary_words() {
        let (_dir, store) = store_with_user_entries(
            r#"
[[entries]]
reading = "まーじゃん"
surfaces = ["マージャン", "麻雀"]

[[entries]]
reading = "ようご"
surfaces = ["用語"]
"#,
        );
        let reading = "まーじゃんようごがぜんぜんへんかんできない";
        // `麻雀用語` は 1 つの漢字 run になるが、`麻雀`＋`用語` として採点されるので
        // カタカナ表記に追い越されない。
        let cands = vec![
            "麻雀用語が全然変換できない".to_string(),
            "マージャン用語が全然変換できない".to_string(),
        ];
        let got = promote_dict_agreeing(&store, reading, cands.clone(), 12, 24.0);
        assert_eq!(got, cands);
    }

    #[test]
    fn applies_learned_word_inside_long_reading() {
        let (_dir, store) = store_with_user_entries("");
        let reading = "みかんのへやのはいけい";
        let cands = vec![
            "蜜柑の部屋の背景".to_string(),
            "みかんの部屋の背景".to_string(),
        ];

        // 学習が無ければ触らない。
        let (got, rewrite) = apply_learned_runs(&store, reading, cands.clone());
        assert_eq!(got, cands);
        assert!(rewrite.is_none());

        // 1 回選んだだけなら先頭は変えず、2 番目に足す（断りの学習もしない）。
        store.learn_force("みかん", "美柑");
        let (got, rewrite) = apply_learned_runs(&store, reading, cands.clone());
        assert!(rewrite.is_none());
        assert_eq!(
            got,
            vec![
                "蜜柑の部屋の背景".to_string(),
                "美柑の部屋の背景".to_string(),
                "みかんの部屋の背景".to_string(),
            ]
        );

        // 何度も選んでいれば先頭を書き換える。
        for _ in 0..3 {
            store.learn_force("みかん", "美柑");
        }
        let (got, rewrite) = apply_learned_runs(&store, reading, cands);
        assert_eq!(
            rewrite.unwrap().runs,
            vec![("みかん".to_string(), "蜜柑".to_string())]
        );
        assert_eq!(
            got,
            vec![
                "美柑の部屋の背景".to_string(),
                "蜜柑の部屋の背景".to_string(),
                "みかんの部屋の背景".to_string(),
            ]
        );
    }

    #[test]
    fn keeps_llm_surface_the_user_has_also_chosen() {
        let (_dir, store) = store_with_user_entries("");
        for _ in 0..4 {
            store.learn_force("さくら", "サクラ");
        }
        store.learn_force("さくら", "桜");
        store.learn_force("さくら", "サクラ");
        let cands = vec!["桜が咲いた".to_string()];
        let (got, _) = apply_learned_runs(&store, "さくらがさいた", cands.clone());
        assert_eq!(got, cands);
    }

    #[test]
    fn offers_two_char_learned_word_as_second_candidate() {
        let (_dir, store) = store_with_user_entries("");
        // 何度選んでいても、2 文字の読みは先頭を書き換えない。
        for _ in 0..5 {
            store.learn_force("かわ", "河");
        }
        let cands = vec!["皮に捨てる".to_string(), "かわに捨てる".to_string()];
        let (got, rewrite) = apply_learned_runs(&store, "かわにすてる", cands);
        assert!(rewrite.is_none());
        assert_eq!(
            got,
            vec![
                "皮に捨てる".to_string(),
                "河に捨てる".to_string(),
                "かわに捨てる".to_string(),
            ]
        );
    }

    #[test]
    fn offers_learned_word_for_katakana_run_before_kanji() {
        let (_dir, store) = store_with_user_entries("");
        store.learn_force("まい", "枚");
        let cands = vec!["マイ程度のフォルダ".to_string()];
        let (got, _) = apply_learned_runs(&store, "まいていどのふぉるだ", cands);
        assert_eq!(
            got,
            vec![
                "マイ程度のフォルダ".to_string(),
                "枚程度のフォルダ".to_string(),
            ]
        );
    }

    #[test]
    fn skips_verb_stem_followed_by_inflection() {
        // 実ログで出た誤爆: `入って`→`牌って`、`含んで`→`服んで`、`同じ`→`オナじ`。
        let (_dir, store) = store_with_user_entries("");
        store.learn_force("はい", "牌");
        store.learn_force("ふく", "服");
        store.learn_force("おな", "オナ");
        for (reading, surface) in [
            ("ちからははいっていない", "力は入っていない"),
            ("くちでふくんで", "口で含んで"),
            ("おなじように", "同じように"),
        ] {
            let cands = vec![surface.to_string()];
            let (got, rewrite) = apply_learned_runs(&store, reading, cands.clone());
            assert!(rewrite.is_none(), "{reading}");
            assert_eq!(got, cands, "{reading}");
        }
    }

    #[test]
    fn skips_run_after_honorific_prefix() {
        let (_dir, store) = store_with_user_entries("");
        store.learn_force("なか", "中");
        let cands = vec!["お腹が空いた".to_string()];
        let (got, _) = apply_learned_runs(&store, "おなかがすいた", cands.clone());
        assert_eq!(got, cands);
    }

    #[test]
    fn offers_learned_word_before_particle_or_at_end() {
        let (_dir, store) = store_with_user_entries("");
        store.learn_force("ふく", "服");
        let cands = vec!["その腹ごと".to_string()];
        let (got, _) = apply_learned_runs(&store, "そのふくごと", cands);
        assert_eq!(got[1], "その服ごと");

        let cands = vec!["根元まで口で腹".to_string()];
        let (got, _) = apply_learned_runs(&store, "ねもとまでくちでふく", cands);
        assert_eq!(got[1], "根元まで口で服");
    }

    #[test]
    fn applies_user_word_split_across_runs() {
        let (_dir, store) = store_with_user_entries(
            r#"
[[entries]]
reading = "はいていじゃんそう"
surfaces = ["海底雀荘"]

[[entries]]
reading = "はいてい"
surfaces = ["海底", "ハイテイ"]
"#,
        );
        let reading = "もちべはあきらかにはいていじゃんそうにかたむいている";
        // 実ログで出た 2 つの割れ方: カタカナ＋漢字、漢字＋かな。
        for llm in [
            "モチベは明らかにハイテイ雀荘に傾いている",
            "モチベは明らかに履いていじゃんそうに傾いている",
        ] {
            let (got, rewrite) = apply_user_words(&store, reading, vec![llm.to_string()]);
            assert_eq!(
                got,
                vec![
                    "モチベは明らかに海底雀荘に傾いている".to_string(),
                    llm.to_string(),
                ]
            );
            assert_eq!(rewrite.unwrap().original, llm);
        }

        // LLM が登録表記を出していれば触らない。
        let cands = vec!["モチベは明らかに海底雀荘に傾いている".to_string()];
        let (got, rewrite) = apply_user_words(&store, reading, cands.clone());
        assert_eq!(got, cands);
        assert!(rewrite.is_none());

        // 読み全体が登録語なら merge 側の完全一致に任せる。
        let cands = vec!["ハイテイ雀荘".to_string()];
        let (got, _) = apply_user_words(&store, "はいていじゃんそう", cands.clone());
        assert_eq!(got, cands);

        // 断られた表記を覚えたら、次からは差し替えない。
        store.learn_force("はいていじゃんそう", "ハイテイ雀荘");
        let cands = vec!["モチベは明らかにハイテイ雀荘に傾いている".to_string()];
        let (got, _) = apply_user_words(&store, reading, cands.clone());
        assert_eq!(got, cands);
    }

    #[test]
    fn promotes_learned_inflection_from_nbest() {
        let (_dir, store) = store_with_user_entries("");
        store.learn_force("おもい", "重い");
        let reading = "どうさがおもい";
        let cands = vec![
            "動作が思い".to_string(),
            "動作が重い".to_string(),
            "動作がおもい".to_string(),
        ];
        let close = |_: &str, _: &str| Some(0.17f32);

        let (got, rewrite) = promote_learned_inflection(&store, reading, cands.clone(), &close);
        assert_eq!(got[0], "動作が重い");
        assert_eq!(got[1], "動作が思い");
        assert_eq!(got.len(), 3);
        let rewrite = rewrite.unwrap();
        assert_eq!(rewrite.original, "動作が思い");
        assert_eq!(rewrite.runs, vec![("おもい".to_string(), "思い".to_string())]);

        // LLM がはっきり選んでいる（差が大きい・自信度が不明）なら触らない。
        let far = |_: &str, _: &str| Some(1.0f32);
        let (got, _) = promote_learned_inflection(&store, reading, cands.clone(), &far);
        assert_eq!(got, cands);
        let unknown = |_: &str, _: &str| None;
        let (got, _) = promote_learned_inflection(&store, reading, cands.clone(), &unknown);
        assert_eq!(got, cands);

        // n-best に無い表記は作らない。
        let only = vec!["動作が思い".to_string(), "動作がおもい".to_string()];
        let (got, _) = promote_learned_inflection(&store, reading, only.clone(), &close);
        assert_eq!(got, only);

        // 最後に LLM と同じ表記を選んでいれば触らない（断られた後の状態）。
        // 同じ秒の確定は回数で並ぶので 2 回選ぶ。
        store.learn_force("おもい", "思い");
        store.learn_force("おもい", "思い");
        let (got, rewrite) = promote_learned_inflection(&store, reading, cands.clone(), &close);
        assert_eq!(got, cands);
        assert!(rewrite.is_none());
    }

    #[test]
    fn prefers_kana_copula_at_reading_head() {
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        let reading = "でないとおそくなるのでここにした";
        let cands = s(&["出ないと遅くなるのでここにした", "でないと遅くなるのでここにした"]);
        let close = |_: &str, _: &str| Some(0.08f32);
        let far = |_: &str, _: &str| Some(1.28f32);
        assert_eq!(
            prefer_kana_copula_head(reading, cands.clone(), &close),
            s(&["でないと遅くなるのでここにした", "出ないと遅くなるのでここにした"])
        );
        // LLM が文脈ではっきり `出ないと` と読んだ時は触らない。
        assert_eq!(prefer_kana_copula_head(reading, cands.clone(), &far), cands);
        // n-best に無ければ 2 番目に足す。
        assert_eq!(
            prefer_kana_copula_head("でなければ", s(&["出なければ"]), &close),
            s(&["出なければ", "でなければ"])
        );
        // 文中・空・既にかなは触らない。
        let mid = s(&["家を出ないと"]);
        assert_eq!(
            prefer_kana_copula_head("いえをでないと", mid.clone(), &close),
            mid
        );
        assert!(prefer_kana_copula_head(reading, vec![], &close).is_empty());
        let kana = s(&["でないと、"]);
        assert_eq!(
            prefer_kana_copula_head("でないと、", kana.clone(), &close),
            kana
        );
    }

    #[test]
    fn skips_learned_word_with_particle_as_inflection() {
        // 実ログで出た誤爆: `あしの → 足の` の学習で `脚のある家具` を塗り替えた。
        let (_dir, store) = store_with_user_entries("");
        store.learn_force("あしの", "足の");
        let cands = vec!["脚のある家具".to_string(), "足のある家具".to_string()];
        let close = |_: &str, _: &str| Some(0.09f32);
        let (got, _) = promote_learned_inflection(&store, "あしのあるかぐ", cands.clone(), &close);
        assert_eq!(got, cands);
    }

    const KAKI_DICT: &str = r#"
[[entries]]
reading = "かき"
surfaces = ["書き", "描き", "下記", "買き"]
"#;

    #[test]
    fn offers_stem_rival_as_second_candidate_across_inflections() {
        let (_dir, store) = store_with_user_entries(KAKI_DICT);
        // 選び分けたのは `かく` だけ。`かき` は一度も学習していない。
        store.learn_force("かく", "描く");
        store.learn_force("かく", "書く");
        let reading = "くらげがおおすぎるからかきなおそう";
        let cands = vec![
            "クラゲが多すぎるから書き直そう".to_string(),
            "くらげが多すぎるから書き直そう".to_string(),
        ];
        let close = |_: &str, _: &str| Some(0.1f32);

        // n-best に無ければ 2 番目に足す。先頭は動かさない。
        let (got, offers, rewrite) =
            offer_learned_stems(&store, reading, cands.clone(), &close, true);
        assert_eq!(
            got,
            [
                "クラゲが多すぎるから書き直そう",
                "クラゲが多すぎるから描き直そう",
                "くらげが多すぎるから書き直そう",
            ]
        );
        assert!(rewrite.is_none());
        assert_eq!(offers.len(), 1);
        assert_eq!(offers[0].key, "かき");
        assert_eq!(offers[0].surface, "描き");

        // n-best の下位にあれば 2 番目へ移す（件数は増やさない）。もう一度通しても同じ。
        let mut with_alt = cands.clone();
        with_alt.push("クラゲが多すぎるから描き直そう".to_string());
        let (moved, _, _) = offer_learned_stems(&store, reading, with_alt, &close, false);
        assert_eq!(moved, got);
        let (again, _, _) = offer_learned_stems(&store, reading, moved, &close, true);
        assert_eq!(again, got);
    }

    #[test]
    fn promotes_stem_rival_chosen_later_when_llm_is_unsure() {
        let (_dir, store) = store_with_user_entries(KAKI_DICT);
        store.learn_force("かく", "書く");
        // 最終確定時刻は秒単位。`描` のほうを後に選んだ状態にする。
        std::thread::sleep(std::time::Duration::from_millis(1100));
        store.learn_force("かいた", "描いた");
        store.learn_force("かく", "描く");
        let reading = "えをかきなおそう";
        let cands = vec![
            "絵を書き直そう".to_string(),
            "えを書き直そう".to_string(),
            "絵を描き直そう".to_string(),
        ];
        let close = |_: &str, _: &str| Some(0.2f32);
        let (got, offers, rewrite) =
            offer_learned_stems(&store, reading, cands.clone(), &close, true);
        assert_eq!(got, ["絵を描き直そう", "絵を書き直そう", "えを書き直そう"]);
        assert!(offers.is_empty());
        let rewrite = rewrite.unwrap();
        assert_eq!(rewrite.original, "絵を書き直そう");
        assert_eq!(rewrite.runs, vec![("かき".to_string(), "書き".to_string())]);

        // LLM がはっきり選んでいる・繰り上げ不可のときは 2 番目に置くだけ。
        let far = |_: &str, _: &str| Some(1.0f32);
        let expect = ["絵を書き直そう", "絵を描き直そう", "えを書き直そう"];
        let (got, _, rewrite) = offer_learned_stems(&store, reading, cands.clone(), &far, true);
        assert_eq!(got, expect);
        assert!(rewrite.is_none());
        let (got, _, rewrite) = offer_learned_stems(&store, reading, cands.clone(), &close, false);
        assert_eq!(got, expect);
        assert!(rewrite.is_none());
    }

    #[test]
    fn skips_stem_never_chosen_under_the_same_reading() {
        let (_dir, store) = store_with_user_entries(KAKI_DICT);
        // `買` は語幹の読みが同じでも、`書` と同じ読みキーで選び分けたことが無い。
        store.learn_force("かく", "書く");
        store.learn_force("かう", "買う");
        let cands = vec!["絵を書き直そう".to_string()];
        let close = |_: &str, _: &str| Some(0.1f32);
        let (got, offers, _) =
            offer_learned_stems(&store, "えをかきなおそう", cands.clone(), &close, true);
        assert_eq!(got, cands);
        assert!(offers.is_empty());

        // 選び分けていても、その活用形が辞書に無ければ作らない。
        store.learn_force("かく", "描く");
        let cands = vec!["絵を書こう".to_string()];
        let (got, _, _) = offer_learned_stems(&store, "えをかこう", cands.clone(), &close, true);
        assert_eq!(got, cands);
    }

    #[test]
    fn skips_one_char_reading() {
        let (_dir, store) = store_with_user_entries("");
        store.learn_force("は", "葉");
        let cands = vec!["歯が痛い".to_string()];
        let (got, rewrite) = apply_learned_runs(&store, "はがいたい", cands.clone());
        assert!(rewrite.is_none());
        assert_eq!(got, cands);
    }
}

#[cfg(test)]
mod misread_tests {
    use super::*;

    fn write_dict(path: &std::path::Path, entries: &[(&str, &str)]) {
        // entries は読みの辞書順・1 読み 1 表記
        let mut reading_heap: Vec<u8> = Vec::new();
        let mut surface_heap: Vec<u8> = Vec::new();
        let mut index: Vec<u8> = Vec::new();
        let mut records: Vec<u8> = Vec::new();
        for (i, (r, s)) in entries.iter().enumerate() {
            index.extend((reading_heap.len() as u32).to_le_bytes());
            index.extend((r.len() as u16).to_le_bytes());
            index.extend((i as u32).to_le_bytes());
            index.extend(1u16.to_le_bytes());
            reading_heap.extend(r.as_bytes());
            records.extend((surface_heap.len() as u32).to_le_bytes());
            records.extend((s.len() as u16).to_le_bytes());
            records.extend(100u16.to_le_bytes());
            surface_heap.extend(s.as_bytes());
        }
        let mut data = b"RKND".to_vec();
        for n in [1u32, entries.len() as u32, entries.len() as u32] {
            data.extend(n.to_le_bytes());
        }
        data.extend(index);
        data.extend(reading_heap);
        data.extend(records);
        data.extend(surface_heap);
        std::fs::write(path, data).unwrap();
    }

    #[test]
    fn edit_distance_one() {
        let c = |s: &str| s.chars().collect::<Vec<_>>();
        assert!(edit_distance_is_one(&c("のぎざか"), &c("のぎざ")));
        assert!(edit_distance_is_one(&c("のぎさ"), &c("のぎざ")));
        assert!(!edit_distance_is_one(&c("のぎざ"), &c("のぎざ")));
        assert!(!edit_distance_is_one(&c("のぎざかか"), &c("のぎざ")));
    }

    #[test]
    fn penalizes_dictionary_word_with_other_reading() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.dict");
        write_dict(
            &path,
            &[("ぎざぎざ", "ギザギザ"), ("のぎ", "乃木"), ("のぎざか", "乃木坂")],
        );
        let store = DictStore::load(None, Some(&path), None).unwrap();
        assert!(misread_penalty(&store, "のぎざ", "乃木坂", Some('ぎ')).is_some());
        // 読みが辞書どおりなら減点しない（そもそも run_weight で当たる）
        assert!(misread_penalty(&store, "のぎざか", "乃木坂", None).is_none());
        let out = promote_dict_agreeing(
            &store,
            "すこしのぎざぎざをなおす",
            vec!["少し乃木坂ぎざを直す".into(), "少しのギザギザを直す".into()],
            1,
            24.0,
        );
        assert_eq!(out[0], "少しのギザギザを直す");
    }

    #[test]
    fn voicing_difference_is_not_misread() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.dict");
        write_dict(&path, &[("ほんたな", "本棚")]);
        let store = DictStore::load(None, Some(&path), None).unwrap();
        assert!(misread_penalty(&store, "ほんだな", "本棚", None).is_none());
    }

    /// 実辞書（`RAKUKAN_DICT` で rakukan.dict のパスを渡す。既定は
    /// `%LOCALAPPDATA%\rakukan\dict\rakukan.dict`）。
    fn real_store() -> DictStore {
        let path = std::env::var("RAKUKAN_DICT").unwrap_or_else(|_| {
            format!(
                r"{}\rakukan\dict\rakukan.dict",
                std::env::var("LOCALAPPDATA").unwrap_or_default()
            )
        });
        DictStore::load(None, Some(std::path::Path::new(&path)), None).unwrap()
    }

    /// 実辞書で今回の取り違えが直ること。
    #[test]
    #[ignore]
    fn probe_real_nogizaka() {
        let store = real_store();
        for (reading, cands) in [
            (
                "すこしのぎざぎざをなおす",
                vec![
                    "少し乃木坂ぎざを直す", "少し乃木坂ギザギザを直す", "少しノギザギザを直す",
                    "少し乃木坂ぎざを治す", "少し乃木坂ぎざをなおす", "少しのギザギザを直す",
                    "少し野ぎざぎざを直す", "少しノギザギザを直ス",
                ],
            ),
            (
                "わきはしょうめんからのすこしのぎざぎざをなおす",
                vec![
                    "脇は正面からの少し乃木坂ぎざを直す",
                    "脇は正面からの少しノギザギザを直す",
                    "脇は正面からの少しのギザギザを直す",
                ],
            ),
        ] {
            let cands: Vec<String> = cands.into_iter().map(String::from).collect();
            for c in &cands {
                eprintln!("{c}\t{:?}", dict_agreement_score(&store, reading, c));
            }
            let out = promote_dict_agreeing(&store, reading, cands, 12, 24.0);
            eprintln!("=> {}", out[0]);
            assert!(out[0].contains("のギザギザ"), "{}", out[0]);
        }
    }

    /// 実際に確定された文（読み\t表記）で減点が出ないこと＝誤判定の洗い出し。
    /// `RAKUKAN_PAIRS` に「読み<TAB>確定表記」を 1 行 1 件で並べたファイルを渡す
    /// （rakukan.log の LiveConv 確定と直前の preview の読みから作れる）。
    #[test]
    #[ignore]
    fn probe_real_committed_pairs() {
        let store = real_store();
        let Ok(pairs_path) = std::env::var("RAKUKAN_PAIRS") else {
            eprintln!("RAKUKAN_PAIRS is not set; skipped");
            return;
        };
        let text = std::fs::read_to_string(pairs_path).unwrap();
        let (mut n, mut hits) = (0usize, 0usize);
        let t0 = std::time::Instant::now();
        for line in text.lines() {
            let Some((reading, surface)) = line.split_once('\t') else { continue };
            n += 1;
            let Some(runs) = align(reading, surface) else { continue };
            let r: Vec<char> = reading.chars().collect();
            let mut pos = 0usize;
            for (idx, run) in runs.iter().enumerate() {
                let len = run.reading.chars().count();
                pos += len;
                if run.kind != RunKind::Kanji {
                    continue;
                }
                let ambiguous = runs
                    .get(idx + 1)
                    .and_then(|next| anchor_text(next.kind, &next.surface))
                    .map(|a| {
                        let needle: Vec<char> = a.chars().collect();
                        find_chars(&r, pos + 1, &needle).is_some()
                    })
                    .unwrap_or(false);
                let short = len < run.surface.chars().count()
                    && run.surface.chars().all(is_kanji)
                    && !ambiguous;
                if len < run.surface.chars().count() && !short {
                    continue;
                }
                let misread = !short
                    && len >= MIN_RUN_READING_CHARS
                    && run_weight(&store, &run.reading, &run.surface).is_none()
                    && misread_penalty(&store, &run.reading, &run.surface, r.get(pos).copied())
                        .is_some();
                if short || misread {
                    hits += 1;
                    eprintln!(
                        "HIT\t{}\t{reading}\t{surface}\t{}={}",
                        if short { "short" } else { "misread" },
                        run.surface,
                        run.reading
                    );
                }
            }
        }
        eprintln!("pairs={n} hits={hits} elapsed={:?}", t0.elapsed());
    }
}
