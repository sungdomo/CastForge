//! Always-compiled process-wide verbosity and diagnostic emission helpers.
//!
//! This module provides a single source of truth for quiet/normal/verbose stderr
//! output shared across the CLI, pass pipelines, and codegen backends without
//! depending on CLI-only crates.

use std::fmt;
use std::sync::atomic::{AtomicU8, Ordering};

/// Global stderr verbosity level controlled by `-q`/`--quiet` and `-v`/`--verbose`.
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

    /// Returns `true` when non-fatal status and warning output should be suppressed.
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

static GLOBAL_VERBOSITY: AtomicU8 = AtomicU8::new(Verbosity::Normal.to_u8());

#[cfg(test)]
thread_local! {
    static TEST_VERBOSITY_OVERRIDE: std::cell::Cell<Option<Verbosity>> =
        const { std::cell::Cell::new(None) };
}

/// Updates the active process-wide [`Verbosity`] level.
pub fn set_verbosity(verbosity: Verbosity) {
    #[cfg(test)]
    {
        TEST_VERBOSITY_OVERRIDE.with(|cell| cell.set(Some(verbosity)));
    }
    #[cfg(not(test))]
    {
        GLOBAL_VERBOSITY.store(verbosity.to_u8(), Ordering::Relaxed);
    }
}

/// Returns the active process-wide [`Verbosity`] level.
pub fn verbosity() -> Verbosity {
    #[cfg(test)]
    if let Some(override_level) = TEST_VERBOSITY_OVERRIDE.with(std::cell::Cell::get) {
        return override_level;
    }
    Verbosity::from_u8(GLOBAL_VERBOSITY.load(Ordering::Relaxed))
}

/// Returns `true` when global quiet mode (`-q`/`--quiet`) is active.
pub fn is_quiet() -> bool {
    verbosity().is_quiet()
}

/// Returns `true` when global verbose mode (`-v`/`--verbose`) is active.
pub fn is_verbose() -> bool {
    verbosity().is_verbose()
}

/// Writes a non-fatal status or warning line to stderr unless global quiet mode is active.
pub fn eprintln_status(args: fmt::Arguments<'_>) {
    if !is_quiet() {
        eprintln!("{args}");
    }
}

/// Writes a verbose diagnostic line to stderr only when global verbose mode is active.
pub fn eprintln_verbose(args: fmt::Arguments<'_>) {
    if is_verbose() {
        eprintln!("{args}");
    }
}

/// Emits a non-fatal warning or status line to stderr unless global quiet mode is active.
macro_rules! warn_eprintln {
    ($($arg:tt)*) => {
        $crate::diagnostics::eprintln_status(format_args!($($arg)*))
    };
}

pub(crate) use warn_eprintln;

#[cfg(test)]
pub(crate) mod test_support {
    use super::{TEST_VERBOSITY_OVERRIDE, Verbosity};

    /// RAII guard that scopes a thread-local verbosity override for the current test thread
    /// and restores the previous override state on drop.
    pub(crate) struct ScopedVerbosityGuard {
        previous: Option<Verbosity>,
    }

    impl ScopedVerbosityGuard {
        /// Sets the current test thread's verbosity override to `level`.
        pub(crate) fn set(level: Verbosity) -> Self {
            let previous = TEST_VERBOSITY_OVERRIDE.with(|cell| cell.replace(Some(level)));
            Self { previous }
        }
    }

    impl Drop for ScopedVerbosityGuard {
        fn drop(&mut self) {
            TEST_VERBOSITY_OVERRIDE.with(|cell| cell.set(self.previous));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::ScopedVerbosityGuard;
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
    fn test_global_verbosity_state_and_guard_restoration() {
        let outer = ScopedVerbosityGuard::set(Verbosity::Normal);
        assert_eq!(verbosity(), Verbosity::Normal);
        assert!(!is_quiet());
        assert!(!is_verbose());

        set_verbosity(Verbosity::Quiet);
        assert_eq!(verbosity(), Verbosity::Quiet);
        assert!(is_quiet());
        assert!(!is_verbose());

        set_verbosity(Verbosity::Verbose);
        assert_eq!(verbosity(), Verbosity::Verbose);
        assert!(!is_quiet());
        assert!(is_verbose());

        drop(outer);
        assert_eq!(verbosity(), Verbosity::Normal);
    }
}
