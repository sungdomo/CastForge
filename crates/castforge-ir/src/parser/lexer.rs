//! Span-tracked lexer for CastForge MLIR and StableHLO text (`parser::lexer`).

use super::ParseError;

/// Byte-range and 1-based source coordinates of a lexed token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub line: usize,
    pub col: usize,
    pub start: usize,
    pub end: usize,
}

/// Token variant produced by [`tokenize`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenKind<'a> {
    /// Bare identifier / keyword / dialect op name (`func.func`, `stablehlo.add`, `tensor`).
    BareId(&'a str),
    /// SSA value identifier without leading `%` (`%x`, `%0`, `%v_1`).
    PercentId(&'a str),
    /// Symbol reference without leading `@` (`@main`, `@tenant-prod`, `@"quoted sym"`).
    AtId(String),
    /// Block label without leading `^` (`^bb0`, `^loop`).
    CaretId(&'a str),
    /// Alias or dialect attribute prefix without leading `#` (`#loc1`, `#stablehlo`).
    HashId(&'a str),
    /// Dialect type prefix without leading `!` (`!quant.uniform`, `!mo.buffer`).
    BangId(&'a str),
    /// Unescaped double-quoted string literal (`"..."`).
    StringLit(String),
    /// Unsigned integer or decimal/scientific float literal (`42`, `1.5`, `1e-5`).
    Number(&'a str),
    /// Trimmed raw payload inside `<...>` immediately following `dense` or `dense_resource`.
    DensePayload(&'a str),
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    LAngle,
    RAngle,
    Colon,
    Comma,
    Equal,
    Arrow,
    Question,
    Minus,
    Plus,
    Star,
    Slash,
    Dot,
    Semicolon,
    /// Opening file-level metadata delimiter `{-#`.
    FileMetadataOpen,
    /// Closing file-level metadata delimiter `#-}`.
    FileMetadataClose,
    Eof,
}

/// A lexed token carrying its source [`Span`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token<'a> {
    pub kind: TokenKind<'a>,
    pub span: Span,
}

impl<'a> Token<'a> {
    /// Returns the original source slice covered by this token.
    pub fn slice(&self, src: &'a str) -> &'a str {
        &src[self.span.start..self.span.end]
    }
}

const STRING_PLAIN_ASCII: [bool; 256] = {
    let mut table = [false; 256];
    let mut b = 0x20usize;
    while b <= 0x7e {
        table[b] = b != b'"' as usize && b != b'\\' as usize;
        b += 1;
    }
    table
};

/// Counts Unicode scalar values (1-based column increments) in a valid UTF-8 byte slice.
#[inline]
fn count_utf8_cols(chunk: &[u8]) -> usize {
    if chunk.is_ascii() {
        chunk.len()
    } else {
        chunk.iter().filter(|&&b| (b & 0xc0) != 0x80).count()
    }
}

/// Decodes standard MLIR string escape sequences inside `"..."`.
pub(crate) fn unescape_mlir_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('"') => out.push('"'),
                Some('\'') => out.push('\''),
                Some('\\') => out.push('\\'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

/// Zero-copy (where unescaped) MLIR lexer tracking exact 1-based `(line, col)` spans.
pub struct Lexer<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: usize,
    col: usize,
}

impl<'a> Lexer<'a> {
    /// Constructs a new [`Lexer`] positioned at the start of `src`.
    pub fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            line: 1,
            col: 1,
        }
    }

    /// Tokenizes the entire input stream, ending with [`TokenKind::Eof`].
    pub fn tokenize_all(mut self) -> Result<Vec<Token<'a>>, ParseError> {
        let initial_cap = (self.bytes.len() / 16).clamp(16, 4096);
        let mut tokens = Vec::with_capacity(initial_cap);
        loop {
            let tok = self.next_token()?;
            let is_dense = matches!(tok.kind, TokenKind::BareId("dense" | "dense_resource"));
            let is_eof = matches!(tok.kind, TokenKind::Eof);
            tokens.push(tok);
            if is_eof {
                break;
            }
            if is_dense {
                self.skip_ws_and_comments();
                if self.peek_byte(0) == Some(b'<') {
                    tokens.push(self.scan_raw_angle_payload()?);
                }
            }
        }
        Ok(tokens)
    }

    /// Scans a balanced `<...>` payload (tracking nested `<...>` and quoted strings with escapes)
    /// into a single borrowed [`TokenKind::DensePayload`] slice while maintaining exact `(line,
    /// col)` coordinates.
    fn scan_raw_angle_payload(&mut self) -> Result<Token<'a>, ParseError> {
        let bytes = self.bytes;
        let len = bytes.len();
        let open_line = self.line;
        let open_col = self.col;
        let open_start = self.pos;

        // Opening `<` already verified by caller.
        let mut pos = self.pos.saturating_add(1);
        let mut line = self.line;
        let mut col = self.col.saturating_add(1);
        let content_start = pos;
        let mut depth = 1usize;

        while pos < len {
            let rem = &bytes[pos..];
            let limit_rel = memchr::memchr3(b'>', b'<', b'\n', rem).unwrap_or(rem.len());
            let next_rel = memchr::memchr2(b'"', b'/', &rem[..limit_rel]).unwrap_or(limit_rel);
            if next_rel > 0 {
                col = col.saturating_add(count_utf8_cols(&rem[..next_rel]));
                pos = pos.saturating_add(next_rel);
            }
            let Some(&b) = bytes.get(pos) else {
                break;
            };
            if b == b'<' {
                depth = depth.saturating_add(1);
                pos = pos.saturating_add(1);
                col = col.saturating_add(1);
            } else if b == b'>' {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    let content_end = pos;
                    pos = pos.saturating_add(1);
                    col = col.saturating_add(1);
                    self.pos = pos;
                    self.line = line;
                    self.col = col;
                    return Ok(Token {
                        kind: TokenKind::DensePayload(self.src[content_start..content_end].trim()),
                        span: Span {
                            line: open_line,
                            col: open_col,
                            start: open_start,
                            end: pos,
                        },
                    });
                }
                pos = pos.saturating_add(1);
                col = col.saturating_add(1);
            } else if b == b'/' {
                if bytes.get(pos.saturating_add(1)) == Some(&b'/') {
                    pos = pos.saturating_add(2);
                    col = col.saturating_add(2);
                    let comment_rem = &bytes[pos..];
                    let comment_len =
                        memchr::memchr(b'\n', comment_rem).unwrap_or(comment_rem.len());
                    if comment_len > 0 {
                        col = col.saturating_add(count_utf8_cols(&comment_rem[..comment_len]));
                        pos = pos.saturating_add(comment_len);
                    }
                } else {
                    pos = pos.saturating_add(1);
                    col = col.saturating_add(1);
                }
            } else if b == b'"' {
                let q_line = line;
                let q_col = col;
                let q_start = pos;
                let mut closed = false;
                pos = pos.saturating_add(1);
                col = col.saturating_add(1);
                while pos < len {
                    let str_rem = &bytes[pos..];
                    let str_rel =
                        memchr::memchr3(b'"', b'\\', b'\n', str_rem).unwrap_or(str_rem.len());
                    if str_rel > 0 {
                        col = col.saturating_add(count_utf8_cols(&str_rem[..str_rel]));
                        pos = pos.saturating_add(str_rel);
                    }
                    let Some(&sb) = bytes.get(pos) else {
                        break;
                    };
                    if sb == b'\\' {
                        pos = pos.saturating_add(1);
                        col = col.saturating_add(1);
                        if let Some(&eb) = bytes.get(pos) {
                            if eb == b'\n' {
                                pos = pos.saturating_add(1);
                                line = line.saturating_add(1);
                                col = 1;
                            } else if eb < 0x80 {
                                pos = pos.saturating_add(1);
                                col = col.saturating_add(1);
                            } else if let Some(ch) = self.src[pos..].chars().next() {
                                pos = pos.saturating_add(ch.len_utf8());
                                col = col.saturating_add(1);
                            } else {
                                pos = pos.saturating_add(1);
                                col = col.saturating_add(1);
                            }
                        }
                    } else if sb == b'"' {
                        pos = pos.saturating_add(1);
                        col = col.saturating_add(1);
                        closed = true;
                        break;
                    } else if sb == b'\n' {
                        pos = pos.saturating_add(1);
                        line = line.saturating_add(1);
                        col = 1;
                    }
                }
                if !closed {
                    self.pos = pos;
                    self.line = line;
                    self.col = col;
                    return Err(ParseError::Syntax {
                        line: q_line,
                        col: q_col,
                        span: Span {
                            line: q_line,
                            col: q_col,
                            start: q_start,
                            end: pos,
                        },
                        message: "Unterminated string literal".to_string(),
                    });
                }
            } else if b == b'\n' {
                pos = pos.saturating_add(1);
                line = line.saturating_add(1);
                col = 1;
            }
        }

        self.pos = pos;
        self.line = line;
        self.col = col;
        Err(ParseError::Syntax {
            line: open_line,
            col: open_col,
            span: Span {
                line: open_line,
                col: open_col,
                start: open_start,
                end: pos,
            },
            message: "Unclosed `<` delimiter".to_string(),
        })
    }

    fn peek_byte(&self, offset: usize) -> Option<u8> {
        self.bytes.get(self.pos + offset).copied()
    }

    fn advance_ascii(&mut self, count: usize) {
        for _ in 0..count {
            if let Some(b) = self.bytes.get(self.pos).copied() {
                self.pos += 1;
                if b == b'\n' {
                    self.line += 1;
                    self.col = 1;
                } else {
                    self.col += 1;
                }
            }
        }
    }

    fn skip_ws_and_comments(&mut self) {
        let bytes = self.bytes;
        let len = bytes.len();
        loop {
            while self.pos < len {
                let b = bytes[self.pos];
                if b == b'\n' {
                    self.pos += 1;
                    self.line += 1;
                    self.col = 1;
                } else if b.is_ascii_whitespace() || b == 0x0b {
                    self.pos += 1;
                    self.col += 1;
                } else if b < 0x80 {
                    break;
                } else if let Some(ch) = self.src[self.pos..].chars().next() {
                    if ch.is_whitespace() {
                        self.pos += ch.len_utf8();
                        self.col += 1;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            if self.pos + 1 < len && bytes[self.pos] == b'/' && bytes[self.pos + 1] == b'/' {
                self.pos += 2;
                self.col += 2;
                while self.pos < len {
                    let b = bytes[self.pos];
                    if b == b'\n' {
                        break;
                    }
                    if b < 0x80 {
                        self.pos += 1;
                        self.col += 1;
                    } else if let Some(ch) = self.src[self.pos..].chars().next() {
                        self.pos += ch.len_utf8();
                        self.col += 1;
                    } else {
                        self.pos += 1;
                        self.col += 1;
                    }
                }
                continue;
            }
            break;
        }
    }

    fn scan_sigil_ident(&mut self, start_line: usize, start_col: usize, sigil: char) -> &'a str {
        let id_start = self.pos;
        while let Some(b) = self.peek_byte(0) {
            if b == b'-' && self.peek_byte(1) == Some(b'>') {
                break;
            }
            if is_sigil_ident_char(b) {
                self.advance_ascii(1);
            } else {
                break;
            }
        }
        let _ = (start_line, start_col, sigil);
        &self.src[id_start..self.pos]
    }

    fn scan_string_literal(
        &mut self,
        start_line: usize,
        start_col: usize,
        start_pos: usize,
    ) -> Result<String, ParseError> {
        let bytes = self.bytes;
        let len = bytes.len();
        // Opening `"` already verified at `self.pos`.
        self.advance_ascii(1);
        let raw_start = self.pos;
        let mut pos = self.pos;
        let mut line = self.line;
        let mut col = self.col;
        let mut has_escape = false;
        while pos < len {
            let run_start = pos;
            while pos < len && STRING_PLAIN_ASCII[bytes[pos] as usize] {
                pos += 1;
            }
            col += pos - run_start;
            if pos >= len {
                break;
            }
            let b = bytes[pos];
            if b == b'"' {
                let raw_inner = &self.src[raw_start..pos];
                self.pos = pos + 1;
                self.line = line;
                self.col = col + 1;
                return Ok(if has_escape {
                    unescape_mlir_string(raw_inner)
                } else {
                    raw_inner.to_string()
                });
            }
            if b == b'\\' {
                has_escape = true;
                pos += 1;
                col += 1;
                if pos < len {
                    let eb = bytes[pos];
                    if eb == b'\n' {
                        pos += 1;
                        line += 1;
                        col = 1;
                    } else if eb < 0x80 {
                        pos += 1;
                        col += 1;
                    } else {
                        let ch = self.src[pos..].chars().next().unwrap_or(' ');
                        pos += ch.len_utf8();
                        col += 1;
                    }
                }
                continue;
            }
            if b == b'\n' {
                pos += 1;
                line += 1;
                col = 1;
            } else if b < 0x80 {
                pos += 1;
                col += 1;
            } else {
                let ch = self.src[pos..].chars().next().unwrap_or(' ');
                pos += ch.len_utf8();
                col += 1;
            }
        }
        self.pos = pos;
        self.line = line;
        self.col = col;
        Err(ParseError::Syntax {
            line: start_line,
            col: start_col,
            span: Span {
                line: start_line,
                col: start_col,
                start: start_pos,
                end: self.pos,
            },
            message: "Unterminated string literal".to_string(),
        })
    }

    fn scan_number(&mut self) -> &'a str {
        let bytes = self.bytes;
        let len = bytes.len();
        let start = self.pos;
        let mut pos = start;
        while pos < len && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        if pos + 1 < len && bytes[pos] == b'.' && bytes[pos + 1].is_ascii_digit() {
            pos += 2;
            while pos < len && bytes[pos].is_ascii_digit() {
                pos += 1;
            }
        }
        if pos < len && matches!(bytes[pos], b'e' | b'E') {
            let exp_digits = if pos + 1 < len && matches!(bytes[pos + 1], b'+' | b'-') {
                pos + 2
            } else {
                pos + 1
            };
            if exp_digits < len && bytes[exp_digits].is_ascii_digit() {
                pos = exp_digits + 1;
                while pos < len && bytes[pos].is_ascii_digit() {
                    pos += 1;
                }
            }
        }
        self.col += pos - start;
        self.pos = pos;
        &self.src[start..pos]
    }

    fn next_token(&mut self) -> Result<Token<'a>, ParseError> {
        self.skip_ws_and_comments();
        let line = self.line;
        let col = self.col;
        let start = self.pos;

        let Some(b) = self.peek_byte(0) else {
            return Ok(Token {
                kind: TokenKind::Eof,
                span: Span {
                    line,
                    col,
                    start,
                    end: start,
                },
            });
        };

        let kind = match b {
            b'(' => {
                self.advance_ascii(1);
                TokenKind::LParen
            }
            b')' => {
                self.advance_ascii(1);
                TokenKind::RParen
            }
            b'{' => {
                if self.peek_byte(1) == Some(b'-') && self.peek_byte(2) == Some(b'#') {
                    self.advance_ascii(3);
                    TokenKind::FileMetadataOpen
                } else {
                    self.advance_ascii(1);
                    TokenKind::LBrace
                }
            }
            b'}' => {
                self.advance_ascii(1);
                TokenKind::RBrace
            }
            b'[' => {
                self.advance_ascii(1);
                TokenKind::LBracket
            }
            b']' => {
                self.advance_ascii(1);
                TokenKind::RBracket
            }
            b'<' => {
                self.advance_ascii(1);
                TokenKind::LAngle
            }
            b'>' => {
                self.advance_ascii(1);
                TokenKind::RAngle
            }
            b':' => {
                self.advance_ascii(1);
                TokenKind::Colon
            }
            b',' => {
                self.advance_ascii(1);
                TokenKind::Comma
            }
            b'=' => {
                self.advance_ascii(1);
                TokenKind::Equal
            }
            b'?' => {
                self.advance_ascii(1);
                TokenKind::Question
            }
            b'+' => {
                self.advance_ascii(1);
                TokenKind::Plus
            }
            b'*' => {
                self.advance_ascii(1);
                TokenKind::Star
            }
            b'/' => {
                self.advance_ascii(1);
                TokenKind::Slash
            }
            b'.' => {
                self.advance_ascii(1);
                TokenKind::Dot
            }
            b';' => {
                self.advance_ascii(1);
                TokenKind::Semicolon
            }
            b'-' => {
                if self.peek_byte(1) == Some(b'>') {
                    self.advance_ascii(2);
                    TokenKind::Arrow
                } else {
                    self.advance_ascii(1);
                    TokenKind::Minus
                }
            }
            b'"' => TokenKind::StringLit(self.scan_string_literal(line, col, start)?),
            b'%' => {
                self.advance_ascii(1);
                let id = self.scan_sigil_ident(line, col, '%');
                if id.is_empty() {
                    return Err(ParseError::Syntax {
                        line,
                        col,
                        span: Span {
                            line,
                            col,
                            start,
                            end: self.pos,
                        },
                        message: "Expected SSA identifier after `%`".to_string(),
                    });
                }
                TokenKind::PercentId(id)
            }
            b'@' => {
                self.advance_ascii(1);
                if self.peek_byte(0) == Some(b'"') {
                    let sym = self.scan_string_literal(line, col, start)?;
                    TokenKind::AtId(sym)
                } else {
                    let id = self.scan_sigil_ident(line, col, '@');
                    if id.is_empty() {
                        return Err(ParseError::Syntax {
                            line,
                            col,
                            span: Span {
                                line,
                                col,
                                start,
                                end: self.pos,
                            },
                            message: "Expected symbol identifier after `@`".to_string(),
                        });
                    }
                    TokenKind::AtId(id.to_string())
                }
            }
            b'^' => {
                self.advance_ascii(1);
                let id = self.scan_sigil_ident(line, col, '^');
                if id.is_empty() {
                    return Err(ParseError::Syntax {
                        line,
                        col,
                        span: Span {
                            line,
                            col,
                            start,
                            end: self.pos,
                        },
                        message: "Expected block identifier after `^`".to_string(),
                    });
                }
                TokenKind::CaretId(id)
            }
            b'#' => {
                if self.peek_byte(1) == Some(b'-') && self.peek_byte(2) == Some(b'}') {
                    self.advance_ascii(3);
                    TokenKind::FileMetadataClose
                } else {
                    self.advance_ascii(1);
                    let id = self.scan_sigil_ident(line, col, '#');
                    if id.is_empty() {
                        return Err(ParseError::Syntax {
                            line,
                            col,
                            span: Span {
                                line,
                                col,
                                start,
                                end: self.pos,
                            },
                            message: "Expected attribute/location alias after `#`".to_string(),
                        });
                    }
                    TokenKind::HashId(id)
                }
            }
            b'!' => {
                self.advance_ascii(1);
                let id = self.scan_sigil_ident(line, col, '!');
                if id.is_empty() {
                    return Err(ParseError::Syntax {
                        line,
                        col,
                        span: Span {
                            line,
                            col,
                            start,
                            end: self.pos,
                        },
                        message: "Expected dialect type identifier after `!`".to_string(),
                    });
                }
                TokenKind::BangId(id)
            }
            b'0'..=b'9' => TokenKind::Number(self.scan_number()),
            _ if is_bare_id_start(b) => {
                let id_start = self.pos;
                self.advance_ascii(1);
                while let Some(ch) = self.peek_byte(0) {
                    if is_bare_id_continue(ch) {
                        self.advance_ascii(1);
                    } else {
                        break;
                    }
                }
                TokenKind::BareId(&self.src[id_start..self.pos])
            }
            _ => {
                let ch = self.src[self.pos..].chars().next().unwrap_or('?');
                return Err(ParseError::Syntax {
                    line,
                    col,
                    span: Span {
                        line,
                        col,
                        start,
                        end: (start + ch.len_utf8()).min(self.src.len()),
                    },
                    message: format!("Unexpected character `{ch}`"),
                });
            }
        };

        Ok(Token {
            kind,
            span: Span {
                line,
                col,
                start,
                end: self.pos,
            },
        })
    }
}

/// Tokenizes `src` into a stream of [`Token`]s ending with [`TokenKind::Eof`].
pub fn tokenize<'a>(src: &'a str) -> Result<Vec<Token<'a>>, ParseError> {
    Lexer::new(src).tokenize_all()
}

fn is_bare_id_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_bare_id_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'$')
}

fn is_sigil_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'$' | b'-')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lexer_tokens_spans_and_escapes() {
        let src = concat!(
            "// comment with \"ignored\" quotes\n",
            "module @\"tenant-prod\" {\n",
            "  func.func @f(%x_0: tensor<2x4xf32>, %b: !mo.bundle<tensor<2xf32>>) {\n",
            "    %y = \"stablehlo.custom\"(%x_0) ",
            "{msg = \"a\\nb\\t\\\"c\\\"\"} : (tensor<2x4xf32>) -> tensor<2x4xf32>\n",
            "  }\n",
            "}\n"
        );
        let tokens = tokenize(src).expect("tokenize valid MLIR");
        assert_eq!(tokens[0].kind, TokenKind::BareId("module"));
        assert_eq!(tokens[0].span.line, 2);
        assert_eq!(tokens[0].span.col, 1);
        assert_eq!(tokens[1].kind, TokenKind::AtId("tenant-prod".to_string()));
        assert!(tokens.iter().any(|t| t.kind == TokenKind::PercentId("x_0")));
        assert!(
            tokens
                .iter()
                .any(|t| t.kind == TokenKind::BangId("mo.bundle"))
        );
        assert!(
            tokens
                .iter()
                .any(|t| t.kind == TokenKind::StringLit("a\nb\t\"c\"".to_string()))
        );
        assert_eq!(tokens.last().map(|t| &t.kind), Some(&TokenKind::Eof));
    }

    #[test]
    fn test_lexer_rejects_unterminated_string_and_bad_char() {
        let err = tokenize("module @m { \"unclosed }").expect_err("unterminated quote fails");
        assert!(matches!(
            err,
            ParseError::Syntax {
                line: 1,
                col: 13,
                ..
            }
        ));

        let bad_char = tokenize("module @m { ~ }").expect_err("stray ~ fails");
        assert!(matches!(
            bad_char,
            ParseError::Syntax {
                line: 1,
                col: 13,
                ..
            }
        ));
    }

    #[test]
    fn test_lexer_dense_payload_constant_token_count() {
        let small = "dense<[[1.0, 2.0], [3.0, 4.0]]>";
        let small_tokens = tokenize(small).expect("tokenize small dense");
        assert_eq!(small_tokens.len(), 3); // BareId("dense"), DensePayload, Eof
        assert_eq!(small_tokens[0].kind, TokenKind::BareId("dense"));
        assert_eq!(
            small_tokens[1].kind,
            TokenKind::DensePayload("[[1.0, 2.0], [3.0, 4.0]]")
        );
        assert_eq!(small_tokens[1].slice(small), "<[[1.0, 2.0], [3.0, 4.0]]>");

        let large_elems = (0..1024)
            .map(|i| format!("{:.2}", i as f32 * 0.25))
            .collect::<Vec<_>>()
            .join(", ");
        let large = format!("dense<[{large_elems}]>");
        let large_tokens = tokenize(&large).expect("tokenize large dense");
        assert_eq!(large_tokens.len(), small_tokens.len());
        assert_eq!(large_tokens[0].kind, TokenKind::BareId("dense"));
        assert!(matches!(large_tokens[1].kind, TokenKind::DensePayload(_)));
    }

    #[test]
    fn test_lexer_dense_splat_resource_hex_and_quoted_escapes() {
        let splat_tokens = tokenize("dense<0.5>").expect("tokenize splat");
        assert_eq!(splat_tokens.len(), 3);
        assert_eq!(splat_tokens[1].kind, TokenKind::DensePayload("0.5"));

        let res_tokens = tokenize("dense_resource<weight_0>").expect("tokenize dense_resource");
        assert_eq!(res_tokens.len(), 3);
        assert_eq!(res_tokens[0].kind, TokenKind::BareId("dense_resource"));
        assert_eq!(res_tokens[1].kind, TokenKind::DensePayload("weight_0"));

        let hex_src = r#"dense<"0x3F800000"> : tensor<1xf32>"#;
        let hex_tokens = tokenize(hex_src).expect("tokenize hex dense");
        assert_eq!(
            hex_tokens[1].kind,
            TokenKind::DensePayload(r#""0x3F800000""#)
        );

        // Quoted strings containing `>` and escaped quotes must not close the outer `<...>`.
        let quoted_src = r#"dense<"a>b\"c\\"> : tensor<1x!str>"#;
        let quoted_tokens = tokenize(quoted_src).expect("tokenize quoted dense");
        assert_eq!(
            quoted_tokens[1].kind,
            TokenKind::DensePayload(r#""a>b\"c\\""#)
        );
        assert_eq!(quoted_tokens[2].kind, TokenKind::Colon);

        // Nested `<...>` inside payload must stay balanced.
        let nested_src = "dense<foo<bar>> : tensor<1xf32>";
        let nested_tokens = tokenize(nested_src).expect("tokenize nested angles");
        assert_eq!(nested_tokens[1].kind, TokenKind::DensePayload("foo<bar>"));
        assert_eq!(nested_tokens[2].kind, TokenKind::Colon);
    }

    #[test]
    fn test_lexer_dense_multiline_spans_and_unclosed_error() {
        let multiline = concat!(
            "  %c = stablehlo.constant dense<[\n",
            "    [1.0, 2.0],\n",
            "    [3.0, 4.0]\n",
            "  ]> : tensor<2x2xf32>\n",
        );
        let tokens = tokenize(multiline).expect("tokenize multiline dense");
        let colon = tokens
            .iter()
            .find(|t| t.kind == TokenKind::Colon)
            .expect("colon token after dense payload");
        assert_eq!(colon.span.line, 4);
        assert_eq!(colon.span.col, 6);

        let unclosed = "module @m {\n  %c = stablehlo.constant dense<[1.0, 2.0]\n";
        let err = tokenize(unclosed).expect_err("unclosed dense< must fail");
        assert!(matches!(
            err,
            ParseError::Syntax {
                line: 2,
                col: 32,
                span: Span {
                    line: 2,
                    col: 32,
                    ..
                },
                ..
            }
        ));

        // Line comments inside `<...>` containing `>` must not prematurely close the payload.
        let with_comment = "dense<[ // ignore > \"unclosed\n  1.0, 2.0\n]> : tensor<2xf32>";
        let c_tokens = tokenize(with_comment).expect("tokenize dense with line comment");
        assert_eq!(c_tokens[0].kind, TokenKind::BareId("dense"));
        assert!(matches!(c_tokens[1].kind, TokenKind::DensePayload(_)));
        assert_eq!(c_tokens[2].kind, TokenKind::Colon);

        // Unterminated string literal inside `<...>` reports the exact opening quote span.
        let bad_str = "dense<\"unterminated> : tensor<1xf32>";
        let str_err = tokenize(bad_str).expect_err("unterminated string in dense< must fail");
        assert!(matches!(
            str_err,
            ParseError::Syntax {
                line: 1,
                col: 7,
                span: Span {
                    line: 1,
                    col: 7,
                    start: 6,
                    ..
                },
                ..
            }
        ));
    }

    #[test]
    fn test_scan_raw_angle_payload_bulk_utf8_comments_escapes_and_spans() {
        // Multi-line payload mixing nested `<...>`, single `/`, `//` comment with UTF-8 and `>`,
        // escaped quotes/newlines/UTF-8 inside strings, and UTF-8 outside strings.
        let src = concat!(
            "dense<\n",
            "  a/b + nested<x> // comment 🚀 > \"ignored\n",
            "  \"esc\\\"\\\\\\n\\é>still_str\n",
            "  line4\" + héllo 🚀\n",
            "> : tensor<1xf32>\n",
        );
        let tokens = tokenize(src).expect("tokenize complex dense payload");
        assert_eq!(tokens[0].kind, TokenKind::BareId("dense"));
        assert!(matches!(tokens[1].kind, TokenKind::DensePayload(_)));
        assert_eq!(tokens[1].span.line, 1);
        assert_eq!(tokens[1].span.col, 6);
        assert_eq!(tokens[2].kind, TokenKind::Colon);
        assert_eq!(tokens[2].span.line, 5);
        assert_eq!(tokens[2].span.col, 3);

        // Single-line UTF-8 inside `<...>` advances column by Unicode scalar count, not bytes.
        let utf8_line = "dense<héllo 🚀> : tensor<1xf32>";
        let utf8_tokens = tokenize(utf8_line).expect("tokenize utf8 dense payload");
        assert_eq!(utf8_tokens[1].kind, TokenKind::DensePayload("héllo 🚀"));
        // "dense<" (6 cols) + "héllo 🚀" (7 chars) + ">" (1 col) + " " (1 col) => `:` at col 16.
        assert_eq!(utf8_tokens[2].kind, TokenKind::Colon);
        assert_eq!(utf8_tokens[2].span.line, 1);
        assert_eq!(utf8_tokens[2].span.col, 16);

        // Unterminated string after UTF-8 and multiline content reports exact opening quote span.
        let bad_utf8_str = "dense<héllo\n  // 🚀\n  \"unclosed\\";
        let err = tokenize(bad_utf8_str).expect_err("unterminated string after utf8 must fail");
        assert!(matches!(
            err,
            ParseError::Syntax {
                line: 3,
                col: 3,
                span: Span {
                    line: 3,
                    col: 3,
                    end,
                    ..
                },
                ..
            } if end == bad_utf8_str.len()
        ));

        // Unclosed nested `<` reports exact opening `<` span.
        let unclosed_nested = "  dense<outer<inner>";
        let nested_err =
            tokenize(unclosed_nested).expect_err("unclosed nested angle payload must fail");
        assert!(matches!(
            nested_err,
            ParseError::Syntax {
                line: 1,
                col: 8,
                span: Span {
                    line: 1,
                    col: 8,
                    start: 7,
                    end,
                },
                ..
            } if end == unclosed_nested.len()
        ));
    }

    #[test]
    fn test_lexer_file_metadata_delimiters_and_aliases() {
        let src = concat!(
            "#loc0 = loc(\"m.py\":1:1)\n",
            "module @m {\n",
            "  %w = stablehlo.constant dense_resource<w0> : tensor<2xf32> loc(#loc0)\n",
            "}\n",
            "{-#\n",
            "  dialect_resources: {\n",
            "    builtin: {\n",
            "      w0: \"0x080000000000803F00000040\"\n",
            "    }\n",
            "  }\n",
            "#-}\n",
        );
        let tokens = tokenize(src).expect("tokenize file metadata with aliases and resource");
        assert_eq!(tokens[0].kind, TokenKind::HashId("loc0"));
        assert!(
            tokens
                .iter()
                .any(|t| t.kind == TokenKind::DensePayload("w0"))
        );
        let open = tokens
            .iter()
            .find(|t| t.kind == TokenKind::FileMetadataOpen)
            .expect("FileMetadataOpen token");
        assert_eq!(open.span.line, 5);
        assert_eq!(open.span.col, 1);
        assert_eq!(open.slice(src), "{-#");
        let close = tokens
            .iter()
            .find(|t| t.kind == TokenKind::FileMetadataClose)
            .expect("FileMetadataClose token");
        assert_eq!(close.span.line, 11);
        assert_eq!(close.span.col, 1);
        assert_eq!(close.slice(src), "#-}");

        // Ensure `{` followed by `-` without `#` and `#alias-name` still lex normally.
        let non_meta = "{-1} #alias-1";
        let nm_tokens = tokenize(non_meta).expect("tokenize non-metadata brace and alias");
        assert_eq!(nm_tokens[0].kind, TokenKind::LBrace);
        assert_eq!(nm_tokens[1].kind, TokenKind::Minus);
        assert_eq!(nm_tokens[2].kind, TokenKind::Number("1"));
        assert_eq!(nm_tokens[3].kind, TokenKind::RBrace);
        assert_eq!(nm_tokens[4].kind, TokenKind::HashId("alias-1"));
    }

    #[test]
    fn test_lexer_string_literal_spans_escaped_multiline_and_utf8() {
        // Escaped quotes/backslashes/newlines, raw multiline, and multi-byte UTF-8 scalars.
        let src = concat!(
            "\"plain_ascii\" ",
            "\"esc\\\"\\\\\\nend\" ",
            "\"line1\n  line2\" ",
            "\"héllo 🚀\" ",
            "\"esc_nl\\\nnext\" ",
            "after\n",
        );
        let tokens = tokenize(src).expect("tokenize varied string literals");

        assert_eq!(
            tokens[0].kind,
            TokenKind::StringLit("plain_ascii".to_string())
        );
        assert_eq!(tokens[0].span.line, 1);
        assert_eq!(tokens[0].span.col, 1);

        assert_eq!(
            tokens[1].kind,
            TokenKind::StringLit("esc\"\\\nend".to_string())
        );
        assert_eq!(tokens[1].span.line, 1);
        assert_eq!(tokens[1].span.col, 15);

        assert_eq!(
            tokens[2].kind,
            TokenKind::StringLit("line1\n  line2".to_string())
        );
        assert_eq!(tokens[2].span.line, 1);
        assert_eq!(tokens[2].span.col, 30);

        // After "line1\n  line2" (line 2, col 1..=8), space at col 9, UTF-8 string starts col 10.
        assert_eq!(tokens[3].kind, TokenKind::StringLit("héllo 🚀".to_string()));
        assert_eq!(tokens[3].span.line, 2);
        assert_eq!(tokens[3].span.col, 10);

        // "héllo 🚀" has 9 Unicode scalar values (opening quote + 7 chars + closing quote),
        // so it occupies cols 10..=18, space at col 19, next string starts at col 20.
        assert_eq!(tokens[4].span.line, 2);
        assert_eq!(tokens[4].span.col, 20);

        // After escaped raw newline inside tokens[4], "next\"" occupies cols 1..=5 on line 3,
        // space at col 6, `after` starts at line 3, col 7.
        assert_eq!(tokens[5].kind, TokenKind::BareId("after"));
        assert_eq!(tokens[5].span.line, 3);
        assert_eq!(tokens[5].span.col, 7);

        // Unterminated multiline string with trailing backslash reports exact opening quote span.
        let bad = "foo\n  \"unterminated\n  trailing\\";
        let err = tokenize(bad).expect_err("unterminated string must fail");
        assert!(matches!(
            err,
            ParseError::Syntax {
                line: 2,
                col: 3,
                span: Span {
                    line: 2,
                    col: 3,
                    start: 6,
                    end,
                },
                ..
            } if end == bad.len()
        ));
    }
}
