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
        let mut tokens = Vec::new();
        loop {
            let tok = self.next_token()?;
            let is_eof = matches!(tok.kind, TokenKind::Eof);
            tokens.push(tok);
            if is_eof {
                break;
            }
        }
        Ok(tokens)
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
        loop {
            while let Some(ch) = self.src[self.pos..].chars().next() {
                if ch.is_whitespace() {
                    self.pos += ch.len_utf8();
                    if ch == '\n' {
                        self.line += 1;
                        self.col = 1;
                    } else {
                        self.col += 1;
                    }
                } else {
                    break;
                }
            }
            if self.peek_byte(0) == Some(b'/') && self.peek_byte(1) == Some(b'/') {
                self.advance_ascii(2);
                while self.pos < self.bytes.len() && self.bytes[self.pos] != b'\n' {
                    let ch = self.src[self.pos..].chars().next().unwrap_or(' ');
                    self.pos += ch.len_utf8();
                    self.col += 1;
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
        // Opening `"` already verified at `self.pos`.
        self.advance_ascii(1);
        let raw_start = self.pos;
        let mut has_escape = false;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'\\' {
                has_escape = true;
                self.advance_ascii(1);
                if self.pos < self.bytes.len() {
                    let ch = self.src[self.pos..].chars().next().unwrap_or(' ');
                    self.pos += ch.len_utf8();
                    if ch == '\n' {
                        self.line += 1;
                        self.col = 1;
                    } else {
                        self.col += 1;
                    }
                }
                continue;
            }
            if b == b'"' {
                let raw_inner = &self.src[raw_start..self.pos];
                self.advance_ascii(1);
                return Ok(if has_escape {
                    unescape_mlir_string(raw_inner)
                } else {
                    raw_inner.to_string()
                });
            }
            let ch = self.src[self.pos..].chars().next().unwrap_or(' ');
            self.pos += ch.len_utf8();
            if ch == '\n' {
                self.line += 1;
                self.col = 1;
            } else {
                self.col += 1;
            }
        }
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
        let start = self.pos;
        while self.peek_byte(0).is_some_and(|b| b.is_ascii_digit()) {
            self.advance_ascii(1);
        }
        if self.peek_byte(0) == Some(b'.') && self.peek_byte(1).is_some_and(|b| b.is_ascii_digit())
        {
            self.advance_ascii(1);
            while self.peek_byte(0).is_some_and(|b| b.is_ascii_digit()) {
                self.advance_ascii(1);
            }
        }
        if matches!(self.peek_byte(0), Some(b'e' | b'E')) {
            let exp_has_digits = match self.peek_byte(1) {
                Some(b'+' | b'-') => self.peek_byte(2).is_some_and(|b| b.is_ascii_digit()),
                Some(b) => b.is_ascii_digit(),
                None => false,
            };
            if exp_has_digits {
                self.advance_ascii(1);
                if matches!(self.peek_byte(0), Some(b'+' | b'-')) {
                    self.advance_ascii(1);
                }
                while self.peek_byte(0).is_some_and(|b| b.is_ascii_digit()) {
                    self.advance_ascii(1);
                }
            }
        }
        &self.src[start..self.pos]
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
                self.advance_ascii(1);
                TokenKind::LBrace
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
}
