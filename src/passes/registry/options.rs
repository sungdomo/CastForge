//! Strict, typed key-value option parser shared by pass factories and translator chains.

use super::PassOptions;
use anyhow::{Result, anyhow};
use indexmap::IndexMap;
use std::collections::HashSet;

/// Strict, typed parser for key-value [`PassOptions`] with alias support and consumed-key tracking.
///
/// Every parsing error includes the pass or stage `context`, offending option key, invalid value,
/// and expected format. Call [`OptionParser::finish`] after reading all supported options to
/// reject any unrecognized keys.
pub struct OptionParser<'a> {
    context: &'a str,
    opts: &'a PassOptions,
    consumed: HashSet<String>,
    conflicts: Vec<String>,
}

impl<'a> OptionParser<'a> {
    /// Creates a new [`OptionParser`] for `context` (pass or translator stage name).
    pub fn new(context: &'a str, opts: &'a PassOptions) -> Self {
        Self {
            context,
            opts,
            consumed: HashSet::new(),
            conflicts: Vec::new(),
        }
    }

    /// Returns `true` if any of `keys` is present in the underlying options map.
    pub fn has_any(&self, keys: &[&str]) -> bool {
        keys.iter().any(|k| self.opts.contains_key(*k))
    }

    /// Peeks at the raw string value for `key` without marking it consumed.
    pub fn peek(&self, key: &str) -> Option<&'a str> {
        self.opts.get(key).map(String::as_str)
    }

    /// Finds the first present key in `keys`, marks it consumed, and returns `(key, value)`.
    ///
    /// If multiple aliases in `keys` are present simultaneously, records a conflict reported by
    /// [`OptionParser::finish`] instead of failing with a misleading unrecognized-option error.
    pub fn get_str(&mut self, keys: &[&str]) -> Option<(&'a str, &'a str)> {
        let mut first: Option<(&'a str, &'a str)> = None;
        let mut extras: Vec<&'a str> = Vec::new();
        for &key in keys {
            if let Some((k, v)) = self.opts.get_key_value(key) {
                self.consumed.insert(k.clone());
                if first.is_none() {
                    first = Some((k.as_str(), v.as_str()));
                } else {
                    extras.push(k.as_str());
                }
            }
        }
        if let Some((first_k, _)) = first
            && !extras.is_empty()
        {
            let mut all = vec![first_k];
            all.extend(extras);
            self.conflicts.push(format!(
                "{}: conflicting option aliases `{}` (provide only one)",
                self.context,
                all.join("`, `")
            ));
        }
        first
    }

    /// Returns an optional owned string for the first matching key in `keys`.
    pub fn string_opt(&mut self, keys: &[&str]) -> Option<String> {
        self.get_str(keys).map(|(_, v)| v.to_string())
    }

    /// Returns an owned string for the first matching key in `keys`, or `default` if absent.
    pub fn string_or(&mut self, keys: &[&str], default: &str) -> String {
        self.string_opt(keys).unwrap_or_else(|| default.to_string())
    }

    /// Returns a required string option for the first matching key in `keys`, or an error if
    /// absent.
    pub fn required_string(&mut self, keys: &[&str]) -> Result<String> {
        self.string_opt(keys).ok_or_else(|| {
            let primary = keys.first().copied().unwrap_or("option");
            anyhow!("{}: missing required option `{primary}`", self.context)
        })
    }

    /// Strictly parses an optional boolean (`true`, `false`, `1`, `0`, `yes`, `no`,
    /// case-insensitive).
    pub fn bool_opt(&mut self, keys: &[&str]) -> Result<Option<bool>> {
        let Some((key, val)) = self.get_str(keys) else {
            return Ok(None);
        };
        let parsed = parse_strict_bool(self.context, key, val)?;
        Ok(Some(parsed))
    }

    /// Strictly parses a boolean option, returning `default` when none of `keys` is present.
    pub fn bool_or(&mut self, keys: &[&str], default: bool) -> Result<bool> {
        Ok(self.bool_opt(keys)?.unwrap_or(default))
    }

    /// Strictly parses an optional `u8` integer.
    pub fn u8_opt(&mut self, keys: &[&str]) -> Result<Option<u8>> {
        self.parse_typed(keys, "an unsigned 8-bit integer (0..=255)")
    }

    /// Strictly parses a `u8` integer, returning `default` when absent.
    pub fn u8_or(&mut self, keys: &[&str], default: u8) -> Result<u8> {
        Ok(self.u8_opt(keys)?.unwrap_or(default))
    }

    /// Strictly parses an optional `u32` integer.
    pub fn u32_opt(&mut self, keys: &[&str]) -> Result<Option<u32>> {
        self.parse_typed(keys, "an unsigned 32-bit integer")
    }

    /// Strictly parses a `u32` integer, returning `default` when absent.
    pub fn u32_or(&mut self, keys: &[&str], default: u32) -> Result<u32> {
        Ok(self.u32_opt(keys)?.unwrap_or(default))
    }

    /// Strictly parses an optional `usize` integer.
    pub fn usize_opt(&mut self, keys: &[&str]) -> Result<Option<usize>> {
        self.parse_typed(keys, "a non-negative integer")
    }

    /// Strictly parses a `usize` integer, returning `default` when absent.
    pub fn usize_or(&mut self, keys: &[&str], default: usize) -> Result<usize> {
        Ok(self.usize_opt(keys)?.unwrap_or(default))
    }

    /// Strictly parses an optional `i64` integer.
    pub fn i64_opt(&mut self, keys: &[&str]) -> Result<Option<i64>> {
        self.parse_typed(keys, "an integer")
    }

    /// Strictly parses an `i64` integer, returning `default` when absent.
    pub fn i64_or(&mut self, keys: &[&str], default: i64) -> Result<i64> {
        Ok(self.i64_opt(keys)?.unwrap_or(default))
    }

    /// Strictly parses an optional `f32` floating-point number.
    pub fn f32_opt(&mut self, keys: &[&str]) -> Result<Option<f32>> {
        let Some((key, val)) = self.get_str(keys) else {
            return Ok(None);
        };
        match val.trim().parse::<f32>() {
            Ok(v) if v.is_finite() => Ok(Some(v)),
            _ => Err(anyhow!(
                "{}: invalid value `{val}` for option `{key}` \
                 (expected a finite floating-point number)",
                self.context
            )),
        }
    }

    /// Strictly parses an `f32` floating-point number, returning `default` when absent.
    pub fn f32_or(&mut self, keys: &[&str], default: f32) -> Result<f32> {
        Ok(self.f32_opt(keys)?.unwrap_or(default))
    }

    /// Strictly parses an optional `f64` floating-point number.
    pub fn f64_opt(&mut self, keys: &[&str]) -> Result<Option<f64>> {
        let Some((key, val)) = self.get_str(keys) else {
            return Ok(None);
        };
        match val.trim().parse::<f64>() {
            Ok(v) if v.is_finite() => Ok(Some(v)),
            _ => Err(anyhow!(
                "{}: invalid value `{val}` for option `{key}` \
                 (expected a finite floating-point number)",
                self.context
            )),
        }
    }

    /// Strictly parses an `f64` floating-point number, returning `default` when absent.
    pub fn f64_or(&mut self, keys: &[&str], default: f64) -> Result<f64> {
        Ok(self.f64_opt(keys)?.unwrap_or(default))
    }

    /// Strictly parses an optional enum or structured value using `parse_fn`.
    pub fn enum_opt<T, F>(
        &mut self,
        keys: &[&str],
        expected: &str,
        parse_fn: F,
    ) -> Result<Option<T>>
    where
        F: FnOnce(&str) -> Option<T>,
    {
        let Some((key, val)) = self.get_str(keys) else {
            return Ok(None);
        };
        parse_fn(val).map(Some).ok_or_else(|| {
            anyhow!(
                "{}: invalid value `{val}` for option `{key}` (expected {expected})",
                self.context
            )
        })
    }

    /// Strictly parses an enum or structured value, returning `default` when absent.
    pub fn enum_or<T, F>(
        &mut self,
        keys: &[&str],
        default: T,
        expected: &str,
        parse_fn: F,
    ) -> Result<T>
    where
        F: FnOnce(&str) -> Option<T>,
    {
        Ok(self.enum_opt(keys, expected, parse_fn)?.unwrap_or(default))
    }

    /// Strictly parses an optional custom value whose parser returns `Result<T>`.
    pub fn parse_opt<T, F>(&mut self, keys: &[&str], parse_fn: F) -> Result<Option<T>>
    where
        F: FnOnce(&str) -> Result<T>,
    {
        let Some((key, val)) = self.get_str(keys) else {
            return Ok(None);
        };
        parse_fn(val).map(Some).map_err(|err| {
            anyhow!(
                "{}: invalid value `{val}` for option `{key}`: {err}",
                self.context
            )
        })
    }

    /// Strictly parses an `MxNxK` integer triple (e.g. `16x16x16`), returning `default` when
    /// absent.
    pub fn mma_tile_or(
        &mut self,
        keys: &[&str],
        default: (i64, i64, i64),
    ) -> Result<(i64, i64, i64)> {
        let Some((key, val)) = self.get_str(keys) else {
            return Ok(default);
        };
        let mut parts = Vec::with_capacity(3);
        for part in val.split(['x', 'X', ',', '_']) {
            match part.trim().parse::<i64>() {
                Ok(n) if n > 0 => parts.push(n),
                _ => {
                    return Err(anyhow!(
                        "{}: invalid value `{val}` for option `{key}` \
                         (expected positive MxNxK integer triple, e.g. 16x16x16)",
                        self.context
                    ));
                }
            }
        }
        if parts.len() != 3 {
            return Err(anyhow!(
                "{}: invalid value `{val}` for option `{key}` \
                 (expected positive MxNxK integer triple, e.g. 16x16x16)",
                self.context
            ));
        }
        Ok((parts[0], parts[1], parts[2]))
    }

    /// Parses all `dim.<name>=<int>` symbolic dimension bindings and marks them consumed.
    pub fn dim_bindings(&mut self) -> Result<IndexMap<String, i64>> {
        let mut bindings = IndexMap::new();
        for (k, v) in self.opts {
            let Some(dim_name) = k.strip_prefix("dim.") else {
                continue;
            };
            if dim_name.is_empty() {
                return Err(anyhow!(
                    "{}: empty symbolic dimension name in option `{k}` \
                     (expected `dim.<name>=<int>`)",
                    self.context
                ));
            }
            let n = v.trim().parse::<i64>().map_err(|_| {
                anyhow!(
                    "{}: invalid value `{v}` for option `{k}` \
                     (expected positive integer for symbolic dimension `{dim_name}`)",
                    self.context
                )
            })?;
            if n <= 0 {
                return Err(anyhow!(
                    "{}: invalid value `{n}` for option `{k}` \
                     (symbolic dimension `{dim_name}` must be positive)",
                    self.context
                ));
            }
            self.consumed.insert(k.clone());
            bindings.insert(dim_name.to_string(), n);
        }
        Ok(bindings)
    }

    /// Validates that no alias conflicts occurred and every key in `opts` was consumed.
    pub fn finish(&self) -> Result<()> {
        if let Some(msg) = self.conflicts.first() {
            return Err(anyhow!("{msg}"));
        }
        let unconsumed: Vec<&str> = self
            .opts
            .keys()
            .filter(|k| !self.consumed.contains(*k))
            .map(String::as_str)
            .collect();
        if unconsumed.is_empty() {
            Ok(())
        } else if unconsumed.len() == 1 {
            Err(anyhow!(
                "{}: unrecognized option `{}`",
                self.context,
                unconsumed[0]
            ))
        } else {
            Err(anyhow!(
                "{}: unrecognized options `{}`",
                self.context,
                unconsumed.join("`, `")
            ))
        }
    }

    fn parse_typed<T: std::str::FromStr>(
        &mut self,
        keys: &[&str],
        expected: &str,
    ) -> Result<Option<T>> {
        let Some((key, val)) = self.get_str(keys) else {
            return Ok(None);
        };
        val.trim().parse::<T>().map(Some).map_err(|_| {
            anyhow!(
                "{}: invalid value `{val}` for option `{key}` (expected {expected})",
                self.context
            )
        })
    }
}

fn parse_strict_bool(context: &str, key: &str, val: &str) -> Result<bool> {
    match val.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" => Ok(true),
        "false" | "0" | "no" => Ok(false),
        _ => Err(anyhow!(
            "{context}: invalid boolean value `{val}` for option `{key}` \
             (expected: true, false, 1, 0, yes, or no)"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_option_parser_strict_types_and_unconsumed_keys() {
        let mut opts = PassOptions::new();
        opts.insert("bits".into(), "4".into());
        opts.insert("awq_salient".into(), "YES".into());
        opts.insert("alpha".into(), "0.5".into());
        opts.insert("dim.B".into(), "8".into());

        let mut p = OptionParser::new("quantize", &opts);
        assert_eq!(p.u8_or(&["bits"], 8).expect("bits"), 4);
        assert!(p.bool_or(&["awq_salient"], false).expect("awq_salient"));
        assert!((p.f32_or(&["alpha"], 1.0).expect("alpha") - 0.5).abs() < 1e-6);
        let dims = p.dim_bindings().expect("dim bindings");
        assert_eq!(dims.get("B"), Some(&8));
        p.finish().expect("all keys consumed");

        let mut bad_bool = PassOptions::new();
        bad_bool.insert("awq_salient".into(), "flase".into());
        let mut pb = OptionParser::new("quantize", &bad_bool);
        let err = pb
            .bool_or(&["awq_salient"], true)
            .expect_err("invalid bool");
        let msg = err.to_string();
        assert!(msg.contains("quantize"));
        assert!(msg.contains("awq_salient"));
        assert!(msg.contains("flase"));

        let mut bad_int = PassOptions::new();
        bad_int.insert("bits".into(), "four".into());
        let mut pi = OptionParser::new("quantize", &bad_int);
        let err = pi.u8_or(&["bits"], 8).expect_err("invalid u8");
        let msg = err.to_string();
        assert!(msg.contains("quantize"));
        assert!(msg.contains("bits"));
        assert!(msg.contains("four"));

        let mut extra = PassOptions::new();
        extra.insert("unknown_key".into(), "99".into());
        let pe = OptionParser::new("codegen-rust", &extra);
        let err = pe.finish().expect_err("unconsumed key");
        assert!(err.to_string().contains("unknown_key"));
    }
}
