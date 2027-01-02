//! Shared CLI output configuration for global color and verbosity flags.

pub use crate::diagnostics::Verbosity;
use crate::ir::ColorChoice;
use std::fmt;
use std::sync::atomic::{AtomicU8, Ordering};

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

/// Updates the active CLI output configuration for the current process.
pub fn set_output_config(config: CliOutputConfig) {
    GLOBAL_COLOR_CHOICE.store(color_to_u8(config.color), Ordering::Relaxed);
    crate::diagnostics::set_verbosity(config.verbosity);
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
    crate::diagnostics::verbosity()
}

/// Returns `true` when global `--quiet` mode is active.
pub fn is_quiet() -> bool {
    crate::diagnostics::is_quiet()
}

/// Returns `true` when global `--verbose` mode is active.
pub fn is_verbose() -> bool {
    crate::diagnostics::is_verbose()
}

/// Writes an informational status line to stderr unless `--quiet` is active.
pub(crate) fn eprintln_status(args: fmt::Arguments<'_>) {
    crate::diagnostics::eprintln_status(args);
}

/// Writes a verbose diagnostic line to stderr only when `--verbose` is active.
pub(crate) fn eprintln_verbose(args: fmt::Arguments<'_>) {
    crate::diagnostics::eprintln_verbose(args);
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
    use crate::diagnostics::test_support::ScopedVerbosityGuard;

    #[test]
    fn test_output_config_delegates_verbosity_to_core_diagnostics() {
        let _guard = ScopedVerbosityGuard::set(Verbosity::Normal);
        let prev_color = color_choice();

        set_output_config(CliOutputConfig::new(ColorChoice::Never, true, false));
        assert!(is_quiet());
        assert!(crate::diagnostics::is_quiet());
        assert_eq!(verbosity(), Verbosity::Quiet);
        assert_eq!(crate::diagnostics::verbosity(), Verbosity::Quiet);

        set_output_config(CliOutputConfig::new(prev_color, false, true));
        assert!(is_verbose());
        assert!(crate::diagnostics::is_verbose());
        assert_eq!(verbosity(), Verbosity::Verbose);
        assert_eq!(crate::diagnostics::verbosity(), Verbosity::Verbose);

        set_output_config(CliOutputConfig::new(prev_color, false, false));
        assert!(!is_quiet());
        assert!(!is_verbose());
    }

    #[test]
    fn test_color_choice_u8_roundtrip() {
        for c in [ColorChoice::Auto, ColorChoice::Always, ColorChoice::Never] {
            assert_eq!(color_from_u8(color_to_u8(c)), c);
        }
    }
}
