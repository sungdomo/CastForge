//! Shared CLI output configuration for global color and verbosity flags.

use crate::ir::ColorChoice;
use std::fmt;
use std::sync::atomic::{AtomicU8, Ordering};

/// Global CLI stderr verbosity level controlled by `-q`/`--quiet` and `-v`/`--verbose`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Verbosity {
    /// Suppress non-fatal informational status and warning output on stderr.
    Quiet,
    /// Emit standard informational status output on stderr (default).
    #[default]
    Normal,
    /// Emit standard status output plus additional verbose execution details on stderr.
    Verbose,
}

impl Verbosity {
    /// Resolves a [`Verbosity`] level from mutually exclusive `quiet` and `verbose` flags.
    pub const fn from_flags(quiet: bool, verbose: bool) -> Self {
        if quiet {
            Self::Quiet
        } else if verbose {
            Self::Verbose
        } else {
            Self::Normal
        }
    }

    /// Returns `true` when non-fatal status output should be suppressed.
    pub const fn is_quiet(self) -> bool {
        matches!(self, Self::Quiet)
    }

    /// Returns `true` when additional verbose execution details should be emitted.
    pub const fn is_verbose(self) -> bool {
        matches!(self, Self::Verbose)
    }

    const fn to_u8(self) -> u8 {
        match self {
            Self::Quiet => 0,
            Self::Normal => 1,
            Self::Verbose => 2,
        }
    }

    const fn from_u8(raw: u8) -> Self {
        match raw {
            0 => Self::Quiet,
            2 => Self::Verbose,
            _ => Self::Normal,
        }
    }
}

/// Process-wide CLI output configuration initialized from top-level global flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CliOutputConfig {
    /// Policy controlling ANSI color output in CLI diagnostics.
    pub color: ColorChoice,
    /// Verbosity level controlling non-fatal status and verbose stderr messages.
    pub verbosity: Verbosity,
}

impl CliOutputConfig {
    /// Creates a new [`CliOutputConfig`] from resolved color choice and verbosity flags.
    pub const fn new(color: ColorChoice, quiet: bool, verbose: bool) -> Self {
        Self {
            color,
            verbosity: Verbosity::from_flags(quiet, verbose),
        }
    }
}

const COLOR_AUTO: u8 = 0;
const COLOR_ALWAYS: u8 = 1;
const COLOR_NEVER: u8 = 2;

const fn color_to_u8(choice: ColorChoice) -> u8 {
    match choice {
        ColorChoice::Auto => COLOR_AUTO,
        ColorChoice::Always => COLOR_ALWAYS,
        ColorChoice::Never => COLOR_NEVER,
    }
}

const fn color_from_u8(raw: u8) -> ColorChoice {
    match raw {
        COLOR_ALWAYS => ColorChoice::Always,
        COLOR_NEVER => ColorChoice::Never,
        _ => ColorChoice::Auto,
    }
}

static GLOBAL_COLOR_CHOICE: AtomicU8 = AtomicU8::new(COLOR_AUTO);
static GLOBAL_VERBOSITY: AtomicU8 = AtomicU8::new(1);

/// Updates the active CLI output configuration for the current process.
pub fn set_output_config(config: CliOutputConfig) {
    GLOBAL_COLOR_CHOICE.store(color_to_u8(config.color), Ordering::Relaxed);
    GLOBAL_VERBOSITY.store(config.verbosity.to_u8(), Ordering::Relaxed);
}

/// Returns the active CLI output configuration.
pub fn output_config() -> CliOutputConfig {
    CliOutputConfig {
        color: color_choice(),
        verbosity: verbosity(),
    }
}

/// Returns the active CLI [`ColorChoice`].
pub fn color_choice() -> ColorChoice {
    color_from_u8(GLOBAL_COLOR_CHOICE.load(Ordering::Relaxed))
}

/// Returns the active CLI [`Verbosity`].
pub fn verbosity() -> Verbosity {
    Verbosity::from_u8(GLOBAL_VERBOSITY.load(Ordering::Relaxed))
}

/// Returns `true` when global `--quiet` mode is active.
pub fn is_quiet() -> bool {
    verbosity().is_quiet()
}

/// Returns `true` when global `--verbose` mode is active.
pub fn is_verbose() -> bool {
    verbosity().is_verbose()
}

/// Writes an informational status line to stderr unless `--quiet` is active.
pub(crate) fn eprintln_status(args: fmt::Arguments<'_>) {
    if !is_quiet() {
        eprintln!("{args}");
    }
}

/// Writes a verbose diagnostic line to stderr only when `--verbose` is active.
pub(crate) fn eprintln_verbose(args: fmt::Arguments<'_>) {
    if is_verbose() {
        eprintln!("{args}");
    }
}

/// Emits a non-fatal status or warning line to stderr unless `--quiet` is active.
macro_rules! status_eprintln {
    ($($arg:tt)*) => {
        $crate::cli::output::eprintln_status(format_args!($($arg)*))
    };
}

/// Emits an extra verbose execution detail line to stderr only when `--verbose` is active.
macro_rules! verbose_eprintln {
    ($($arg:tt)*) => {
        $crate::cli::output::eprintln_verbose(format_args!($($arg)*))
    };
}

pub(crate) use status_eprintln;
pub(crate) use verbose_eprintln;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_verbosity_from_flags_and_roundtrip() {
        assert_eq!(Verbosity::from_flags(false, false), Verbosity::Normal);
        assert!(!Verbosity::Normal.is_quiet());
        assert!(!Verbosity::Normal.is_verbose());

        assert_eq!(Verbosity::from_flags(true, false), Verbosity::Quiet);
        assert!(Verbosity::Quiet.is_quiet());
        assert!(!Verbosity::Quiet.is_verbose());

        assert_eq!(Verbosity::from_flags(false, true), Verbosity::Verbose);
        assert!(!Verbosity::Verbose.is_quiet());
        assert!(Verbosity::Verbose.is_verbose());

        for v in [Verbosity::Quiet, Verbosity::Normal, Verbosity::Verbose] {
            assert_eq!(Verbosity::from_u8(v.to_u8()), v);
        }
    }

    #[test]
    fn test_color_choice_u8_roundtrip() {
        for c in [ColorChoice::Auto, ColorChoice::Always, ColorChoice::Never] {
            assert_eq!(color_from_u8(color_to_u8(c)), c);
        }
    }
}
