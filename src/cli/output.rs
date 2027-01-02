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

#[cfg(test)]
thread_local! {
    static TEST_COLOR_CHOICE_OVERRIDE: std::cell::Cell<Option<ColorChoice>> =
        const { std::cell::Cell::new(None) };
}

/// Updates the active CLI output configuration for the current process.
pub fn set_output_config(config: CliOutputConfig) {
    #[cfg(test)]
    {
        TEST_COLOR_CHOICE_OVERRIDE.with(|cell| cell.set(Some(config.color)));
    }
    #[cfg(not(test))]
    {
        GLOBAL_COLOR_CHOICE.store(color_to_u8(config.color), Ordering::Relaxed);
    }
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
    #[cfg(test)]
    if let Some(override_choice) = TEST_COLOR_CHOICE_OVERRIDE.with(std::cell::Cell::get) {
        return override_choice;
    }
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

/// Builds a [`crate::passes::PassManager`] from a CLI pipeline specification string and applies
/// the active CLI `--quiet` setting.
pub(crate) fn build_cli_pass_manager(
    registry: &crate::passes::PassRegistry,
    spec: &str,
) -> anyhow::Result<crate::passes::PassManager> {
    let mut pm = crate::passes::PassManager::from_pipeline_str(registry, spec)?;
    pm.set_quiet(is_quiet());
    Ok(pm)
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

    /// RAII guard that scopes a thread-local [`ColorChoice`] override for tests and restores
    /// the previous override on drop (including on panic).
    struct ScopedColorChoiceGuard {
        previous: Option<ColorChoice>,
    }

    impl ScopedColorChoiceGuard {
        fn set(choice: ColorChoice) -> Self {
            let previous = TEST_COLOR_CHOICE_OVERRIDE.with(|cell| cell.replace(Some(choice)));
            Self { previous }
        }
    }

    impl Drop for ScopedColorChoiceGuard {
        fn drop(&mut self) {
            TEST_COLOR_CHOICE_OVERRIDE.with(|cell| cell.set(self.previous));
        }
    }

    #[test]
    fn test_output_config_delegates_verbosity_to_core_diagnostics() {
        let _verbosity_guard = ScopedVerbosityGuard::set(Verbosity::Normal);
        let _color_guard = ScopedColorChoiceGuard::set(ColorChoice::Auto);

        set_output_config(CliOutputConfig::new(ColorChoice::Never, true, false));
        assert_eq!(color_choice(), ColorChoice::Never);
        assert!(is_quiet());
        assert!(crate::diagnostics::is_quiet());
        assert_eq!(verbosity(), Verbosity::Quiet);
        assert_eq!(crate::diagnostics::verbosity(), Verbosity::Quiet);

        set_output_config(CliOutputConfig::new(ColorChoice::Always, false, true));
        assert_eq!(color_choice(), ColorChoice::Always);
        assert!(is_verbose());
        assert!(crate::diagnostics::is_verbose());
        assert_eq!(verbosity(), Verbosity::Verbose);
        assert_eq!(crate::diagnostics::verbosity(), Verbosity::Verbose);

        set_output_config(CliOutputConfig::new(ColorChoice::Auto, false, false));
        assert_eq!(color_choice(), ColorChoice::Auto);
        assert!(!is_quiet());
        assert!(!is_verbose());
    }

    #[test]
    fn test_scoped_color_choice_guard_restores_on_drop() {
        let outer = ScopedColorChoiceGuard::set(ColorChoice::Auto);
        assert_eq!(color_choice(), ColorChoice::Auto);
        {
            let _inner = ScopedColorChoiceGuard::set(ColorChoice::Never);
            assert_eq!(color_choice(), ColorChoice::Never);
        }
        assert_eq!(color_choice(), ColorChoice::Auto);
        drop(outer);
    }

    #[test]
    fn test_build_cli_pass_manager_wires_quiet_from_cli_verbosity() {
        use crate::ir::Module;
        use crate::passes::{Pass, PassRegistry, PassResult};
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        struct QuietProbePass {
            observed: Arc<AtomicBool>,
        }

        impl Pass for QuietProbePass {
            fn name(&self) -> &'static str {
                "quiet-probe"
            }

            fn description(&self) -> &'static str {
                "Records set_quiet calls for testing"
            }

            fn set_quiet(&mut self, quiet: bool) {
                self.observed.store(quiet, Ordering::SeqCst);
            }

            fn run(&mut self, _module: &mut Module) -> anyhow::Result<PassResult> {
                Ok(PassResult::unchanged(self.name()))
            }
        }

        let observed = Arc::new(AtomicBool::new(false));
        let mut registry = PassRegistry::new();
        let probe_flag = Arc::clone(&observed);
        registry.register(
            "quiet-probe",
            "Records set_quiet calls for testing",
            move |_opts| {
                Ok(Box::new(QuietProbePass {
                    observed: Arc::clone(&probe_flag),
                }))
            },
        );

        let _verbosity_guard = ScopedVerbosityGuard::set(Verbosity::Normal);
        let mut pm = build_cli_pass_manager(&registry, "quiet-probe").expect("normal pm");
        assert!(!observed.load(Ordering::SeqCst));
        pm.set_quiet(true);
        assert!(observed.load(Ordering::SeqCst));

        crate::diagnostics::set_verbosity(Verbosity::Quiet);
        observed.store(false, Ordering::SeqCst);
        let mut pm_quiet = build_cli_pass_manager(&registry, "quiet-probe").expect("quiet pm");
        assert!(observed.load(Ordering::SeqCst));
        pm_quiet.set_quiet(false);
        assert!(!observed.load(Ordering::SeqCst));
    }

    #[test]
    fn test_color_choice_u8_roundtrip() {
        for c in [ColorChoice::Auto, ColorChoice::Always, ColorChoice::Never] {
            assert_eq!(color_from_u8(color_to_u8(c)), c);
        }
    }
}
