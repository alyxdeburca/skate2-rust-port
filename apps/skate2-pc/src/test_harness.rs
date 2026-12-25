//! Deterministic agent test harness (`--test-script <file>`, `SKATE2_TEST_INVARIANTS=1`,
//! `SKATE2_TEST_EVENTS=<path>`).
//!
//! Inert during ordinary player launches. When enabled, drives timed `XboxPadSample` inputs and
//! window/world actions from a plain-text scenario file, checks per-tick runtime invariants
//! (finite transforms, world floor guard, focused redraw stall guard), emits structured JSONL
//! tick telemetry, and validates final assertions on completion.

use skate2_core::XboxPadSample;
use std::{
    collections::BTreeSet,
    fs::{self, File},
    io::{BufWriter, Write as _},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

/// Where a scripted test scenario begins.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum StartMode {
    /// Start in direct controlled gameplay (default for physics/trick scenarios).
    #[default]
    Gameplay,
    /// Start at the native Main Menu frontend.
    MainMenu,
}

/// Timed controller input over the half-open tick interval `[start, end)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct PadSpan {
    pub(crate) start: u64,
    pub(crate) end: u64,
    pub(crate) buttons: u16,
    pub(crate) left_trigger: u8,
    pub(crate) right_trigger: u8,
    pub(crate) left_x: i16,
    pub(crate) left_y: i16,
    pub(crate) right_x: i16,
    pub(crate) right_y: i16,
}

/// Non-pad host or diagnostic actions triggered on an exact tick.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum ScheduledAction {
    Capture,
    ToggleFullscreen,
    RequestMainMenu,
    TextInput(String),
    ActivateChallenge(String),
    SignUpChallenge(String),
    CompleteChallenge(String),
    AbandonChallenge,
    AddCash(i32),
    ForceObjectives,
    Travel {
        position: [f32; 3],
        yaw: f32,
    },
    Teleport {
        position: [f32; 3],
        on_board: bool,
        yaw: f32,
    },
}

/// Runtime invariant configuration checked on every observed tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct InvariantConfig {
    pub(crate) enabled: bool,
    pub(crate) finite_position: bool,
    pub(crate) min_y: Option<f32>,
    pub(crate) max_stall_ms: Option<u64>,
}

impl Default for InvariantConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            finite_position: true,
            min_y: Some(-500.0),
            max_stall_ms: None,
        }
    }
}

/// Final assertions checked once a scenario reaches its completion bound.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct ScenarioAssertions {
    pub(crate) min_ticks: Option<u64>,
    pub(crate) actions_seen: Vec<u16>,
    pub(crate) physicals_seen: Vec<i32>,
    pub(crate) min_position_moved: Option<f32>,
}

/// Parsed `--test-script` scenario definition.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct TestScenario {
    pub(crate) start: StartMode,
    pub(crate) max_ticks: Option<u64>,
    pub(crate) pad_spans: Vec<PadSpan>,
    pub(crate) actions: Vec<(u64, ScheduledAction)>,
    pub(crate) invariants: InvariantConfig,
    pub(crate) assertions: ScenarioAssertions,
}

/// One tick observation passed from `LiveSkatingClient` into [`TestHarness`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct TickObservation {
    pub(crate) sim_tick: u64,
    pub(crate) frontend_tick: u64,
    pub(crate) gameplay: bool,
    pub(crate) focused: bool,
    pub(crate) position: [f32; 3],
    pub(crate) state_ids: Option<(u16, u16, i32)>,
}

/// Rich snapshot published to `<dir>/state.json` after each interactive agent step.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug, Default)]
pub(crate) struct AgentStateSnapshot {
    pub(crate) sim_tick: u64,
    pub(crate) observed_ticks: u64,
    pub(crate) gameplay: bool,
    pub(crate) movie_open: bool,
    pub(crate) main_menu_visible: bool,
    pub(crate) name_prompt_open: bool,
    pub(crate) nickname_prompt_open: bool,
    pub(crate) pause_visible: bool,
    pub(crate) edit_skater_open: bool,
    pub(crate) replay_editor_open: bool,
    pub(crate) career_dialog_open: bool,
    pub(crate) career_overlay_open: bool,
    pub(crate) career_press_a_open: bool,
    pub(crate) career_end_options_ready: bool,
    pub(crate) career_poster_ready: bool,
    pub(crate) career_challenge: Option<String>,
    pub(crate) career_challenge_state: Option<String>,
    pub(crate) position: [f32; 3],
    pub(crate) z_speed: Option<f32>,
    pub(crate) deck_speed: Option<f32>,
    pub(crate) state_ids: Option<(u16, u16, i32)>,
    pub(crate) manual_flags: Option<(bool, bool)>,
    pub(crate) offboard_flags: Option<(bool, bool, bool)>,
}

struct InteractiveControl {
    dir: PathBuf,
    start_gameplay: bool,
    seq: u64,
    cmd_elapsed_ticks: u64,
    remaining_ticks: u64,
    pad_spans: Vec<PadSpan>,
    actions: Vec<(u64, ScheduledAction)>,
    last_dispatched_tick: Option<u64>,
    pending_capture: Option<PathBuf>,
    pending_state: Option<AgentStateSnapshot>,
    record_dir: Option<PathBuf>,
    record_every: u64,
    record_tick_accum: u64,
    record_frame_index: u64,
    pending_record_tmp: Option<PathBuf>,
    pending_record_final: Option<PathBuf>,
    last_cmd_error: Option<String>,
    quit_requested: bool,
}

impl InteractiveControl {
    fn new(dir: PathBuf, start_gameplay: bool) -> Result<Self, String> {
        fs::create_dir_all(&dir)
            .map_err(|error| format!("create agent control dir {}: {error}", dir.display()))?;
        let _ = fs::remove_file(dir.join("cmd.txt"));
        let record_dir = std::env::var_os("SKATE2_AGENT_RECORD_DIR")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from);
        if let Some(rec_dir) = &record_dir {
            fs::create_dir_all(rec_dir)
                .map_err(|error| format!("create agent record dir {}: {error}", rec_dir.display()))?;
        }
        let record_every = std::env::var("SKATE2_AGENT_RECORD_EVERY")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(6)
            .max(1);
        Ok(Self {
            dir,
            start_gameplay,
            seq: 0,
            cmd_elapsed_ticks: 0,
            remaining_ticks: if start_gameplay { 15 } else { 90 },
            pad_spans: Vec::new(),
            actions: Vec::new(),
            last_dispatched_tick: None,
            pending_capture: None,
            pending_state: None,
            record_dir,
            record_every,
            record_tick_accum: 0,
            record_frame_index: 0,
            pending_record_tmp: None,
            pending_record_final: None,
            last_cmd_error: None,
            quit_requested: false,
        })
    }

    fn poll_command(&mut self) -> Result<bool, String> {
        if self.remaining_ticks > 0
            || self.pending_capture.is_some()
            || self.pending_record_tmp.is_some()
            || self.quit_requested
        {
            return Ok(false);
        }
        let cmd_path = self.dir.join("cmd.txt");
        if !cmd_path.is_file() {
            return Ok(false);
        }
        let text = fs::read_to_string(&cmd_path)
            .map_err(|error| format!("read agent cmd {}: {error}", cmd_path.display()))?;
        let _ = fs::remove_file(&cmd_path);
        match parse_interactive_command(&text) {
            Ok(parsed) => {
                self.last_cmd_error = None;
                if parsed.quit {
                    self.quit_requested = true;
                    return Ok(true);
                }
                self.cmd_elapsed_ticks = 0;
                self.remaining_ticks = parsed.ticks.clamp(1, 3600);
                self.pad_spans = parsed.pad_spans;
                self.actions = parsed.actions;
                self.last_dispatched_tick = None;
            }
            Err(error) => {
                eprintln!("agent cmd parse error (kept alive): {error}");
                self.last_cmd_error = Some(error);
                self.cmd_elapsed_ticks = 0;
                self.remaining_ticks = 1;
                self.pad_spans.clear();
                self.actions.clear();
                self.last_dispatched_tick = None;
            }
        }
        Ok(true)
    }

    fn sample_current(&self) -> XboxPadSample {
        sample_from_spans(&self.pad_spans, self.cmd_elapsed_ticks)
    }

    fn take_actions_current(&mut self) -> Vec<ScheduledAction> {
        if self.last_dispatched_tick == Some(self.cmd_elapsed_ticks) {
            return Vec::new();
        }
        self.last_dispatched_tick = Some(self.cmd_elapsed_ticks);
        self.actions
            .iter()
            .filter(|(at, _)| *at == self.cmd_elapsed_ticks)
            .map(|(_, action)| action.clone())
            .collect()
    }

    fn advance_tick(&mut self) -> bool {
        self.cmd_elapsed_ticks += 1;
        self.remaining_ticks = self.remaining_ticks.saturating_sub(1);
        if self.record_dir.is_some() {
            self.record_tick_accum += 1;
        }
        self.remaining_ticks == 0
    }

    fn record_frame_due(&self) -> bool {
        self.record_dir.is_some() && self.record_tick_accum >= self.record_every
    }

    fn queue_record_capture(&mut self) {
        let Some(rec_dir) = &self.record_dir else {
            return;
        };
        self.record_tick_accum = 0;
        self.record_frame_index += 1;
        let final_path = rec_dir.join(format!("rec_{:06}.bmp", self.record_frame_index));
        let tmp_path = rec_dir.join(format!("rec_{:06}.tmp.bmp", self.record_frame_index));
        self.pending_record_tmp = Some(tmp_path);
        self.pending_record_final = Some(final_path);
    }

    fn finalize_record_capture(&mut self) {
        let Some(final_path) = self.pending_record_final.take() else {
            return;
        };
        let Some(rec_dir) = &self.record_dir else {
            return;
        };
        let tmp_path = rec_dir.join(format!("rec_{:06}.tmp.bmp", self.record_frame_index));
        if tmp_path.is_file()
            && let Err(error) = fs::rename(&tmp_path, &final_path)
        {
            eprintln!("agent record rename failed: {error}");
        }
    }

    fn mirror_step_capture_to_record(&mut self, step_frame_path: &Path) {
        if !self.record_frame_due() || !step_frame_path.is_file() {
            return;
        }
        let Some(rec_dir) = &self.record_dir else {
            return;
        };
        self.record_tick_accum = 0;
        self.record_frame_index += 1;
        let tmp_path = rec_dir.join(format!("rec_{:06}.tmp.bmp", self.record_frame_index));
        let final_path = rec_dir.join(format!("rec_{:06}.bmp", self.record_frame_index));
        if let Err(error) = fs::copy(step_frame_path, &tmp_path).and_then(|_| fs::rename(&tmp_path, &final_path)) {
            eprintln!("agent record mirror failed: {error}");
            let _ = fs::remove_file(&tmp_path);
        }
    }

    fn queue_step_capture(&mut self, snapshot: AgentStateSnapshot) {
        self.seq += 1;
        let frame_path = self.dir.join(format!("frame_{:06}.png", self.seq));
        self.pending_capture = Some(frame_path);
        self.pending_state = Some(snapshot);
    }

    fn write_published_state(&mut self) -> Result<(), String> {
        let Some(snapshot) = self.pending_state.take() else {
            return Ok(());
        };
        let frame_name = format!("frame_{:06}.png", self.seq);
        let frame_path = self.dir.join(&frame_name);
        self.mirror_step_capture_to_record(&frame_path);
        let state_json = format_agent_state_json(
            self.seq,
            &frame_name,
            &snapshot,
            self.last_cmd_error.as_deref(),
            self.record_frame_index,
        );
        let tmp_path = self.dir.join("state.json.tmp");
        let final_path = self.dir.join("state.json");
        fs::write(&tmp_path, state_json)
            .map_err(|error| format!("write {}: {error}", tmp_path.display()))?;
        fs::rename(&tmp_path, &final_path)
            .map_err(|error| format!("rename {}: {error}", final_path.display()))?;
        Ok(())
    }
}

/// Active harness state owned by `LiveSkatingClient`.
pub(crate) struct TestHarness {
    scenario: Option<TestScenario>,
    interactive: Option<InteractiveControl>,
    invariants: InvariantConfig,
    events: Option<BufWriter<File>>,
    observed_ticks: u64,
    first_gameplay_position: Option<[f32; 3]>,
    last_gameplay_position: Option<[f32; 3]>,
    actions_seen: BTreeSet<u16>,
    physicals_seen: BTreeSet<i32>,
    last_focused_tick_at: Option<Instant>,
    last_dispatched_action_tick: Option<u64>,
    finalized: bool,
}

impl TestHarness {
    /// Loads the harness from CLI arguments (`--test-script <path>`) and environment variables
    /// (`SKATE2_TEST_SCRIPT`, `SKATE2_TEST_INVARIANTS`, `SKATE2_TEST_EVENTS`).
    pub(crate) fn from_args_and_env(args: &[String]) -> Result<Self, String> {
        let script_path = find_arg_value(args, "--test-script")?
            .or_else(|| std::env::var_os("SKATE2_TEST_SCRIPT").map(PathBuf::from));
        let scenario = match script_path {
            Some(path) => Some(load_scenario(&path)?),
            None => None,
        };
        let agent_dir = find_arg_value(args, "--agent-control")?
            .or_else(|| std::env::var_os("SKATE2_AGENT_CONTROL").map(PathBuf::from));
        let interactive = match agent_dir {
            Some(dir) => {
                let start_gameplay = args.iter().any(|arg| arg == "--agent-start-gameplay")
                    || env_flag_enabled("SKATE2_AGENT_START_GAMEPLAY");
                Some(InteractiveControl::new(dir, start_gameplay)?)
            }
            None => None,
        };
        let mut invariants = scenario.as_ref().map_or_else(InvariantConfig::default, |s| s.invariants);
        if env_flag_enabled("SKATE2_TEST_INVARIANTS") {
            invariants.enabled = true;
        }
        let events = match std::env::var_os("SKATE2_TEST_EVENTS") {
            Some(path) if !path.is_empty() => {
                let path = PathBuf::from(path);
                if let Some(parent) = path.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent)
                        .map_err(|error| format!("create test event dir {}: {error}", parent.display()))?;
                }
                let file = File::create(&path)
                    .map_err(|error| format!("create test events {}: {error}", path.display()))?;
                Some(BufWriter::new(file))
            }
            _ => None,
        };
        Ok(Self {
            scenario,
            interactive,
            invariants,
            events,
            observed_ticks: 0,
            first_gameplay_position: None,
            last_gameplay_position: None,
            actions_seen: BTreeSet::new(),
            physicals_seen: BTreeSet::new(),
            last_focused_tick_at: None,
            last_dispatched_action_tick: None,
            finalized: false,
        })
    }

    /// True when a `--test-script` scenario or `--agent-control` drives pad input.
    pub(crate) fn drives_pad(&self) -> bool {
        self.scenario.is_some() || self.interactive.is_some()
    }

    /// True when interactive `--agent-control` mode is active.
    pub(crate) fn is_interactive(&self) -> bool {
        self.interactive.is_some()
    }

    /// True when an interactive agent requested process exit (`quit`).
    pub(crate) fn quit_requested(&self) -> bool {
        self.interactive
            .as_ref()
            .is_some_and(|control| control.quit_requested)
    }

    /// Polls `<dir>/cmd.txt` for a new interactive agent step when idle.
    pub(crate) fn poll_interactive_command(&mut self) -> Result<(), String> {
        if let Some(control) = self.interactive.as_mut() {
            let _ = control.poll_command()?;
        }
        Ok(())
    }

    /// Remaining budgeted ticks for the current interactive agent command.
    pub(crate) fn interactive_ticks_remaining(&self) -> u64 {
        self.interactive
            .as_ref()
            .map_or(0, |control| control.remaining_ticks)
    }

    /// True while an interactive agent is waiting for the next command or capture flush.
    pub(crate) fn interactive_waiting(&self) -> bool {
        self.interactive.as_ref().is_some_and(|control| {
            control.remaining_ticks == 0
                || control.pending_capture.is_some()
                || control.pending_record_tmp.is_some()
        })
    }

    /// Configured recording cadence in ticks when `SKATE2_AGENT_RECORD_DIR` is enabled.
    pub(crate) fn interactive_record_every(&self) -> Option<u64> {
        self.interactive
            .as_ref()
            .filter(|control| control.record_dir.is_some())
            .map(|control| control.record_every)
    }

    /// True when the continuous recorder is due to write a video frame on this redraw.
    pub(crate) fn record_frame_due(&self) -> bool {
        self.interactive
            .as_ref()
            .is_some_and(InteractiveControl::record_frame_due)
    }

    /// Queues an intermediate continuous-recording frame capture.
    pub(crate) fn queue_record_capture(&mut self) {
        if let Some(control) = self.interactive.as_mut() {
            control.queue_record_capture();
        }
    }

    /// Advances interactive tick budget by one tick; returns true when the step finished and
    /// needs a state + screenshot publication.
    pub(crate) fn finish_interactive_tick(&mut self) -> bool {
        self.interactive
            .as_mut()
            .is_some_and(InteractiveControl::advance_tick)
    }

    /// Queues a frame capture and state snapshot at the end of an interactive step.
    pub(crate) fn queue_interactive_capture(&mut self, snapshot: AgentStateSnapshot) {
        if let Some(control) = self.interactive.as_mut() {
            control.queue_step_capture(snapshot);
        }
    }

    /// Takes the pending interactive capture path for `render_window.rs`.
    pub(crate) fn take_agent_capture_path(&mut self) -> Option<PathBuf> {
        self.interactive
            .as_mut()
            .and_then(|control| control.pending_capture.take())
    }

    /// Publishes `<dir>/state.json` after `render_window.rs` wrote the captured PNG.
    pub(crate) fn on_agent_capture_written(&mut self) {
        if let Some(control) = self.interactive.as_mut()
            && let Err(error) = control.write_published_state()
        {
            eprintln!("agent control state write failed: {error}");
        }
    }

    /// Takes the pending intermediate recording frame path for `render_window.rs`.
    pub(crate) fn take_record_capture_path(&mut self) -> Option<PathBuf> {
        self.interactive
            .as_mut()
            .and_then(|control| control.pending_record_tmp.take())
    }

    /// Atomically publishes the completed recording frame BMP for the video encoder.
    pub(crate) fn on_record_capture_written(&mut self) {
        if let Some(control) = self.interactive.as_mut() {
            control.finalize_record_capture();
        }
    }

    /// True when the scenario or interactive session requested starting at the Main Menu.
    pub(crate) fn starts_in_main_menu(&self) -> bool {
        if let Some(control) = &self.interactive {
            return !control.start_gameplay;
        }
        self.scenario
            .as_ref()
            .is_some_and(|scenario| scenario.start == StartMode::MainMenu)
    }

    /// True when the scenario specifies a finite tick bound (`max_ticks`).
    pub(crate) fn has_completion_bound(&self) -> bool {
        self.scenario
            .as_ref()
            .is_some_and(|scenario| scenario.max_ticks.is_some())
    }

    /// Returns the tick index driving the scenario (`observed_ticks` in Main Menu mode,
    /// `sim_tick` in direct Gameplay mode).
    pub(crate) fn active_tick(&self, sim_tick: u64) -> u64 {
        if self.starts_in_main_menu() {
            self.observed_ticks
        } else {
            sim_tick
        }
    }

    /// True once the scenario's `max_ticks` bound has been reached.
    pub(crate) fn completion_reached(&self, sim_tick: u64) -> bool {
        let Some(limit) = self.scenario.as_ref().and_then(|scenario| scenario.max_ticks) else {
            return false;
        };
        self.active_tick(sim_tick) >= limit
    }

    /// Synthesizes the controller 0 sample for `tick` when a scenario or interactive agent is active.
    pub(crate) fn sample_for_tick(&self, tick: u64) -> Option<XboxPadSample> {
        if let Some(control) = &self.interactive {
            return Some(control.sample_current());
        }
        let scenario = self.scenario.as_ref()?;
        Some(sample_from_spans(&scenario.pad_spans, tick))
    }

    /// Returns scheduled non-pad actions due at `tick`, firing at most once per tick.
    pub(crate) fn take_actions_for_tick(&mut self, tick: u64) -> Vec<ScheduledAction> {
        if let Some(control) = self.interactive.as_mut() {
            return control.take_actions_current();
        }
        if self.last_dispatched_action_tick == Some(tick) {
            return Vec::new();
        }
        self.last_dispatched_action_tick = Some(tick);
        let Some(scenario) = &self.scenario else {
            return Vec::new();
        };
        scenario
            .actions
            .iter()
            .filter(|(at, _)| *at == tick)
            .map(|(_, action)| action.clone())
            .collect()
    }

    /// Checks runtime invariants, records telemetry, and validates final assertions upon
    /// reaching `max_ticks`.
    pub(crate) fn observe_tick(
        &mut self,
        observation: TickObservation,
        now: Instant,
    ) -> Result<(), String> {
        if !self.invariants.enabled && self.events.is_none() && self.scenario.is_none() {
            return Ok(());
        }
        self.observed_ticks += 1;
        if observation.gameplay {
            if self.first_gameplay_position.is_none() {
                self.first_gameplay_position = Some(observation.position);
            }
            self.last_gameplay_position = Some(observation.position);
        }
        if let Some((action, _, physical)) = observation.state_ids {
            self.actions_seen.insert(action);
            self.physicals_seen.insert(physical);
        }
        self.write_tick_event(observation)?;
        if self.invariants.enabled {
            self.check_invariants(observation, now)?;
        }
        if !self.finalized && self.completion_reached(observation.sim_tick) {
            self.finalized = true;
            self.verify_assertions(observation)?;
        }
        Ok(())
    }

    fn check_invariants(&mut self, observation: TickObservation, now: Instant) -> Result<(), String> {
        if self.invariants.finite_position && observation.gameplay {
            let [x, y, z] = observation.position;
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                let message = format!(
                    "invariant violation at sim_tick={}: non-finite position [{x}, {y}, {z}] states={:?}",
                    observation.sim_tick, observation.state_ids
                );
                let _ = self.write_violation(&message);
                return Err(message);
            }
            if let Some(min_y) = self.invariants.min_y
                && y < min_y
            {
                let message = format!(
                    "invariant violation at sim_tick={}: position y={y} fell below min_y={min_y} states={:?}",
                    observation.sim_tick, observation.state_ids
                );
                let _ = self.write_violation(&message);
                return Err(message);
            }
        }
        if let Some(max_stall_ms) = self.invariants.max_stall_ms {
            if observation.focused {
                if let Some(previous) = self.last_focused_tick_at {
                    let elapsed = now.saturating_duration_since(previous);
                    if elapsed > Duration::from_millis(max_stall_ms) {
                        let message = format!(
                            "invariant violation at sim_tick={}: focused tick stall {}ms exceeded max_stall_ms={max_stall_ms}",
                            observation.sim_tick,
                            elapsed.as_millis()
                        );
                        let _ = self.write_violation(&message);
                        return Err(message);
                    }
                }
                self.last_focused_tick_at = Some(now);
            } else {
                self.last_focused_tick_at = None;
            }
        }
        Ok(())
    }

    fn verify_assertions(&mut self, observation: TickObservation) -> Result<(), String> {
        let Some(assertions) = self.scenario.as_ref().map(|scenario| scenario.assertions.clone())
        else {
            return Ok(());
        };
        let active_tick = self.active_tick(observation.sim_tick);
        if let Some(min_ticks) = assertions.min_ticks
            && active_tick < min_ticks
        {
            let message = format!("assertion failed: active_tick={active_tick} < min_ticks={min_ticks}");
            let _ = self.write_violation(&message);
            return Err(message);
        }
        for expected in &assertions.actions_seen {
            if !self.actions_seen.contains(expected) {
                let message = format!(
                    "assertion failed: expected action state {expected} never occurred (seen={:?})",
                    self.actions_seen
                );
                let _ = self.write_violation(&message);
                return Err(message);
            }
        }
        for expected in &assertions.physicals_seen {
            if !self.physicals_seen.contains(expected) {
                let message = format!(
                    "assertion failed: expected physical state {expected} never occurred (seen={:?})",
                    self.physicals_seen
                );
                let _ = self.write_violation(&message);
                return Err(message);
            }
        }
        if let Some(min_moved) = assertions.min_position_moved {
            let moved = match (self.first_gameplay_position, self.last_gameplay_position) {
                (Some(a), Some(b)) => {
                    let dx = b[0] - a[0];
                    let dy = b[1] - a[1];
                    let dz = b[2] - a[2];
                    (dx * dx + dy * dy + dz * dz).sqrt()
                }
                _ => 0.0,
            };
            if moved < min_moved {
                let message = format!(
                    "assertion failed: skater moved {moved:.3}m < assert_position_moved={min_moved:.3}m"
                );
                let _ = self.write_violation(&message);
                return Err(message);
            }
        }
        self.write_summary(observation)?;
        Ok(())
    }

    fn write_tick_event(&mut self, observation: TickObservation) -> Result<(), String> {
        let Some(writer) = self.events.as_mut() else {
            return Ok(());
        };
        let [x, y, z] = observation.position;
        let state_json = match observation.state_ids {
            Some((action, motion, physical)) => {
                format!(r#""action":{action},"motion":{motion},"physical":{physical}"#)
            }
            None => r#""action":null,"motion":null,"physical":null"#.to_owned(),
        };
        writeln!(
            writer,
            r#"{{"type":"tick","sim_tick":{},"frontend_tick":{},"gameplay":{},"focused":{},"pos":[{},{},{}],{}}}"#,
            observation.sim_tick,
            observation.frontend_tick,
            observation.gameplay,
            observation.focused,
            json_f32(x),
            json_f32(y),
            json_f32(z),
            state_json
        )
        .map_err(|error| format!("write test event: {error}"))
    }

    fn write_summary(&mut self, observation: TickObservation) -> Result<(), String> {
        let Some(writer) = self.events.as_mut() else {
            return Ok(());
        };
        writeln!(
            writer,
            r#"{{"type":"summary","status":"pass","observed_ticks":{},"sim_tick":{},"frontend_tick":{}}}"#,
            self.observed_ticks, observation.sim_tick, observation.frontend_tick
        )
        .and_then(|()| writer.flush())
        .map_err(|error| format!("write test summary: {error}"))
    }

    fn write_violation(&mut self, message: &str) -> Result<(), String> {
        let Some(writer) = self.events.as_mut() else {
            return Ok(());
        };
        writeln!(
            writer,
            r#"{{"type":"violation","message":"{}"}}"#,
            escape_json(message)
        )
        .and_then(|()| writer.flush())
        .map_err(|error| format!("write test violation: {error}"))
    }
}

fn sample_from_spans(spans: &[PadSpan], tick: u64) -> XboxPadSample {
    let mut sample = neutral_pad_sample();
    for span in spans {
        if (span.start..span.end).contains(&tick) {
            sample.buttons |= span.buttons;
            if span.left_trigger != 0 {
                sample.left_trigger = span.left_trigger;
            }
            if span.right_trigger != 0 {
                sample.right_trigger = span.right_trigger;
            }
            if span.left_x != 0 {
                sample.left_x = span.left_x;
            }
            if span.left_y != 0 {
                sample.left_y = span.left_y;
            }
            if span.right_x != 0 {
                sample.right_x = span.right_x;
            }
            if span.right_y != 0 {
                sample.right_y = span.right_y;
            }
        }
    }
    sample
}

struct InteractiveCommand {
    ticks: u64,
    pad_spans: Vec<PadSpan>,
    actions: Vec<(u64, ScheduledAction)>,
    quit: bool,
}

fn parse_interactive_command(text: &str) -> Result<InteractiveCommand, String> {
    let mut out = InteractiveCommand {
        ticks: 30,
        pad_spans: Vec::new(),
        actions: Vec::new(),
        quit: false,
    };
    for (index, raw_line) in text.lines().enumerate() {
        let line_no = index + 1;
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("text ") {
            out.actions
                .push((0, ScheduledAction::TextInput(rest.trim().to_owned())));
            continue;
        }
        if let Some(rest) = line.strip_prefix("activate_challenge ") {
            out.actions
                .push((0, ScheduledAction::ActivateChallenge(rest.trim().to_owned())));
            continue;
        }
        if let Some(rest) = line.strip_prefix("sign_up ") {
            out.actions
                .push((0, ScheduledAction::SignUpChallenge(rest.trim().to_owned())));
            continue;
        }
        if let Some(rest) = line.strip_prefix("complete_challenge ") {
            out.actions
                .push((0, ScheduledAction::CompleteChallenge(rest.trim().to_owned())));
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        match tokens.as_slice() {
            ["quit"] => out.quit = true,
            ["ticks", value] => out.ticks = parse_u64(value, "ticks")?,
            ["fullscreen"] => out.actions.push((0, ScheduledAction::ToggleFullscreen)),
            ["main_menu"] => out.actions.push((0, ScheduledAction::RequestMainMenu)),
            ["abandon_challenge"] => out.actions.push((0, ScheduledAction::AbandonChallenge)),
            ["add_cash", value] => {
                let amount = value
                    .parse::<i32>()
                    .map_err(|_| format!("invalid add_cash '{value}'"))?;
                out.actions.push((0, ScheduledAction::AddCash(amount)));
            }
            ["force_objectives"] => out.actions.push((0, ScheduledAction::ForceObjectives)),
            ["pad", range, rest @ ..] => out.pad_spans.push(parse_pad_span(range, rest)?),
            ["travel", x, y, z, yaw] => out.actions.push((
                0,
                ScheduledAction::Travel {
                    position: [parse_f32(x, "x")?, parse_f32(y, "y")?, parse_f32(z, "z")?],
                    yaw: parse_f32(yaw, "yaw")?,
                },
            )),
            ["teleport", x, y, z, on_board, yaw] => {
                let on_board = matches!(*on_board, "1" | "true");
                out.actions.push((
                    0,
                    ScheduledAction::Teleport {
                        position: [parse_f32(x, "x")?, parse_f32(y, "y")?, parse_f32(z, "z")?],
                        on_board,
                        yaw: parse_f32(yaw, "yaw")?,
                    },
                ));
            }
            _ => return Err(format!("cmd line {line_no}: unknown command '{line}'")),
        }
    }
    Ok(out)
}

fn format_agent_state_json(
    seq: u64,
    frame: &str,
    s: &AgentStateSnapshot,
    last_error: Option<&str>,
    recorded_frames: u64,
) -> String {
    let opt_str = |v: &Option<String>| {
        v.as_deref()
            .map_or_else(|| "null".to_owned(), |t| format!("\"{}\"", escape_json(t)))
    };
    let last_error_json = last_error
        .map_or_else(|| "null".to_owned(), |t| format!("\"{}\"", escape_json(t)));
    let opt_f32 = |v: Option<f32>| v.map_or_else(|| "null".to_owned(), json_f32);
    let (action, motion, physical) = match s.state_ids {
        Some((a, m, p)) => (a.to_string(), m.to_string(), p.to_string()),
        None => ("null".to_owned(), "null".to_owned(), "null".to_owned()),
    };
    let (is_manual, is_kickturning) = match s.manual_flags {
        Some((m, k)) => (m.to_string(), k.to_string()),
        None => ("null".to_owned(), "null".to_owned()),
    };
    let (off_jump, off_traj, off_hold) = match s.offboard_flags {
        Some((j, t, h)) => (j.to_string(), t.to_string(), h.to_string()),
        None => ("null".to_owned(), "null".to_owned(), "null".to_owned()),
    };
    format!(
        concat!(
            "{{\"seq\":{},\"frame\":\"{}\",\"recorded_frames\":{},\"last_error\":{},\"sim_tick\":{},\"observed_ticks\":{},\"gameplay\":{},\"movie_open\":{},",
            "\"ui\":{{\"main_menu\":{},\"name_prompt\":{},\"nickname_prompt\":{},\"pause\":{},\"edit_skater\":{},\"replay_editor\":{},",
            "\"career_dialog\":{},\"career_overlay\":{},\"career_press_a\":{},\"career_end_options\":{},\"career_poster\":{}}},",
            "\"career\":{{\"challenge\":{},\"state\":{}}},",
            "\"skater\":{{\"pos\":[{},{},{}],\"z_speed\":{},\"deck_speed\":{},",
            "\"action\":{},\"motion\":{},\"physical\":{},",
            "\"is_manual\":{},\"is_kickturning\":{},\"offboard_jumping\":{},\"offboard_traj_ready\":{},\"offboard_holding_board\":{}}}}}\n"
        ),
        seq,
        escape_json(frame),
        recorded_frames,
        last_error_json,
        s.sim_tick,
        s.observed_ticks,
        s.gameplay,
        s.movie_open,
        s.main_menu_visible,
        s.name_prompt_open,
        s.nickname_prompt_open,
        s.pause_visible,
        s.edit_skater_open,
        s.replay_editor_open,
        s.career_dialog_open,
        s.career_overlay_open,
        s.career_press_a_open,
        s.career_end_options_ready,
        s.career_poster_ready,
        opt_str(&s.career_challenge),
        opt_str(&s.career_challenge_state),
        json_f32(s.position[0]),
        json_f32(s.position[1]),
        json_f32(s.position[2]),
        opt_f32(s.z_speed),
        opt_f32(s.deck_speed),
        action,
        motion,
        physical,
        is_manual,
        is_kickturning,
        off_jump,
        off_traj,
        off_hold,
    )
}

fn neutral_pad_sample() -> XboxPadSample {
    XboxPadSample {
        buttons: 0,
        left_trigger: 0,
        right_trigger: 0,
        left_x: 0,
        left_y: 0,
        right_x: 0,
        right_y: 0,
    }
}

fn env_flag_enabled(name: &str) -> bool {
    std::env::var(name)
        .is_ok_and(|value| matches!(value.trim(), "1" | "true" | "TRUE" | "yes" | "YES"))
}

fn find_arg_value(args: &[String], flag: &str) -> Result<Option<PathBuf>, String> {
    let Some(index) = args.iter().position(|arg| arg == flag) else {
        return Ok(None);
    };
    let value = args
        .get(index + 1)
        .ok_or_else(|| format!("{flag} requires a file path"))?;
    Ok(Some(PathBuf::from(value)))
}

fn load_scenario(path: &Path) -> Result<TestScenario, String> {
    let text = fs::read_to_string(path)
        .map_err(|error| format!("read test scenario {}: {error}", path.display()))?;
    parse_scenario(&text).map_err(|error| format!("{}: {error}", path.display()))
}

/// Parses a plain-text scenario script into a [`TestScenario`].
pub(crate) fn parse_scenario(text: &str) -> Result<TestScenario, String> {
    let mut scenario = TestScenario::default();
    for (index, raw_line) in text.lines().enumerate() {
        let line_no = index + 1;
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        parse_directive(&mut scenario, &tokens)
            .map_err(|error| format!("line {line_no}: {error}"))?;
    }
    Ok(scenario)
}

fn parse_directive(scenario: &mut TestScenario, tokens: &[&str]) -> Result<(), String> {
    match tokens {
        ["start", "gameplay"] => scenario.start = StartMode::Gameplay,
        ["start", "main-menu"] => scenario.start = StartMode::MainMenu,
        ["max_ticks", value] => {
            let parsed = value
                .parse::<u64>()
                .map_err(|_| format!("invalid max_ticks '{value}'"))?;
            if parsed == 0 {
                return Err("max_ticks must be positive".to_owned());
            }
            scenario.max_ticks = Some(parsed);
        }
        ["pad", range, rest @ ..] => {
            scenario.pad_spans.push(parse_pad_span(range, rest)?);
        }
        ["capture", tick] => {
            scenario
                .actions
                .push((parse_u64(tick, "capture tick")?, ScheduledAction::Capture));
        }
        ["fullscreen", tick] => {
            scenario.actions.push((
                parse_u64(tick, "fullscreen tick")?,
                ScheduledAction::ToggleFullscreen,
            ));
        }
        ["main_menu", tick] => {
            scenario.actions.push((
                parse_u64(tick, "main_menu tick")?,
                ScheduledAction::RequestMainMenu,
            ));
        }
        ["travel", tick, x, y, z, yaw] => {
            let at = parse_u64(tick, "travel tick")?;
            let position = [parse_f32(x, "x")?, parse_f32(y, "y")?, parse_f32(z, "z")?];
            let yaw = parse_f32(yaw, "yaw")?;
            scenario
                .actions
                .push((at, ScheduledAction::Travel { position, yaw }));
        }
        ["teleport", tick, x, y, z, on_board, yaw] => {
            let at = parse_u64(tick, "teleport tick")?;
            let position = [parse_f32(x, "x")?, parse_f32(y, "y")?, parse_f32(z, "z")?];
            let on_board = match *on_board {
                "1" | "true" => true,
                "0" | "false" => false,
                other => return Err(format!("invalid on_board '{other}' (expected 0/1/true/false)")),
            };
            let yaw = parse_f32(yaw, "yaw")?;
            scenario.actions.push((
                at,
                ScheduledAction::Teleport {
                    position,
                    on_board,
                    yaw,
                },
            ));
        }
        ["invariants", rest @ ..] => parse_invariants(&mut scenario.invariants, rest)?,
        ["assert_min_ticks", value] => {
            scenario.assertions.min_ticks = Some(parse_u64(value, "assert_min_ticks")?);
        }
        ["assert_action_seen", value] => {
            let id = value
                .parse::<u16>()
                .map_err(|_| format!("invalid action id '{value}'"))?;
            scenario.assertions.actions_seen.push(id);
        }
        ["assert_physical_seen", value] => {
            let id = value
                .parse::<i32>()
                .map_err(|_| format!("invalid physical id '{value}'"))?;
            scenario.assertions.physicals_seen.push(id);
        }
        ["assert_position_moved", value] => {
            scenario.assertions.min_position_moved = Some(parse_f32(value, "assert_position_moved")?);
        }
        _ => return Err(format!("unknown directive '{}'", tokens.join(" "))),
    }
    Ok(())
}

fn parse_pad_span(range: &str, fields: &[&str]) -> Result<PadSpan, String> {
    let (start, end) = range
        .split_once("..")
        .ok_or_else(|| format!("pad range '{range}' must use start..end"))?;
    let start = parse_u64(start, "pad start")?;
    let end = parse_u64(end, "pad end")?;
    if end <= start {
        return Err(format!("pad range {start}..{end} must have end > start"));
    }
    let mut span = PadSpan {
        start,
        end,
        buttons: 0,
        left_trigger: 0,
        right_trigger: 0,
        left_x: 0,
        left_y: 0,
        right_x: 0,
        right_y: 0,
    };
    for field in fields {
        let (key, value) = field
            .split_once('=')
            .ok_or_else(|| format!("pad field '{field}' must be key=value"))?;
        match key {
            "buttons" => span.buttons = parse_u16_hex_or_dec(value)?,
            "lt" => span.left_trigger = value.parse().map_err(|_| format!("invalid lt '{value}'"))?,
            "rt" => span.right_trigger = value.parse().map_err(|_| format!("invalid rt '{value}'"))?,
            "lx" => span.left_x = value.parse().map_err(|_| format!("invalid lx '{value}'"))?,
            "ly" => span.left_y = value.parse().map_err(|_| format!("invalid ly '{value}'"))?,
            "rx" => span.right_x = value.parse().map_err(|_| format!("invalid rx '{value}'"))?,
            "ry" => span.right_y = value.parse().map_err(|_| format!("invalid ry '{value}'"))?,
            other => return Err(format!("unknown pad field '{other}'")),
        }
    }
    Ok(span)
}

fn parse_invariants(config: &mut InvariantConfig, fields: &[&str]) -> Result<(), String> {
    config.enabled = true;
    for field in fields {
        let (key, value) = field
            .split_once('=')
            .ok_or_else(|| format!("invariant field '{field}' must be key=value"))?;
        match key {
            "finite_position" => {
                config.finite_position = match value {
                    "true" | "1" => true,
                    "false" | "0" => false,
                    _ => return Err(format!("invalid finite_position '{value}'")),
                };
            }
            "min_y" => {
                config.min_y = if value == "none" {
                    None
                } else {
                    Some(parse_f32(value, "min_y")?)
                };
            }
            "max_stall_ms" => {
                config.max_stall_ms = if value == "none" {
                    None
                } else {
                    Some(parse_u64(value, "max_stall_ms")?)
                };
            }
            other => return Err(format!("unknown invariant field '{other}'")),
        }
    }
    Ok(())
}

fn parse_u64(value: &str, label: &str) -> Result<u64, String> {
    value
        .parse::<u64>()
        .map_err(|_| format!("invalid {label} '{value}'"))
}

fn parse_f32(value: &str, label: &str) -> Result<f32, String> {
    value
        .parse::<f32>()
        .map_err(|_| format!("invalid {label} '{value}'"))
}

fn parse_u16_hex_or_dec(value: &str) -> Result<u16, String> {
    if let Some(hex) = value.strip_prefix("0x").or_else(|| value.strip_prefix("0X")) {
        u16::from_str_radix(hex, 16).map_err(|_| format!("invalid hex buttons '{value}'"))
    } else {
        value
            .parse::<u16>()
            .map_err(|_| format!("invalid buttons '{value}'"))
    }
}

fn json_f32(value: f32) -> String {
    if value.is_finite() {
        format!("{value:.4}")
    } else {
        "null".to_owned()
    }
}

fn escape_json(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '"' => out.push_str(r#"\""#),
            '\\' => out.push_str(r"\\"),
            '\n' => out.push_str(r"\n"),
            '\r' => out.push_str(r"\r"),
            '\t' => out.push_str(r"\t"),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_full_scenario_and_overlays_pad_spans() {
        let script = r"
            # Sample gameplay scenario
            start gameplay
            max_ticks 120
            invariants finite_position=true min_y=-250.5 max_stall_ms=2000
            pad 10..40 buttons=0x1000 lt=255 lx=16000
            pad 20..30 buttons=0x0100 ry=-32000
            capture 35
            fullscreen 50
            travel 60 1.5 2.5 -3.0 0.75
            teleport 70 4.0 5.0 6.0 1 1.25
            main_menu 100
            assert_min_ticks 120
            assert_action_seen 48
            assert_physical_seen 100
            assert_position_moved 1.5
        ";
        let scenario = parse_scenario(script).expect("scenario parses");
        assert_eq!(scenario.start, StartMode::Gameplay);
        assert_eq!(scenario.max_ticks, Some(120));
        assert!(scenario.invariants.enabled);
        assert_eq!(scenario.invariants.min_y, Some(-250.5));
        assert_eq!(scenario.invariants.max_stall_ms, Some(2000));
        assert_eq!(scenario.actions.len(), 5);
        assert_eq!(scenario.assertions.min_ticks, Some(120));
        assert_eq!(scenario.assertions.actions_seen, vec![48]);
        assert_eq!(scenario.assertions.physicals_seen, vec![100]);

        let harness = TestHarness {
            scenario: Some(scenario),
            interactive: None,
            invariants: InvariantConfig::default(),
            events: None,
            observed_ticks: 0,
            first_gameplay_position: None,
            last_gameplay_position: None,
            actions_seen: BTreeSet::new(),
            physicals_seen: BTreeSet::new(),
            last_focused_tick_at: None,
            last_dispatched_action_tick: None,
            finalized: false,
        };
        let overlap = harness.sample_for_tick(25).expect("sample at 25");
        assert_eq!(overlap.buttons, 0x1100);
        assert_eq!(overlap.left_trigger, 255);
        assert_eq!(overlap.left_x, 16000);
        assert_eq!(overlap.right_y, -32000);
        let neutral = harness.sample_for_tick(5).expect("sample at 5");
        assert_eq!(neutral.buttons, 0);
        assert_eq!(neutral.left_x, 0);
    }

    #[test]
    fn invariant_watchdog_rejects_nan_and_out_of_world() {
        let mut harness = TestHarness {
            scenario: None,
            interactive: None,
            invariants: InvariantConfig {
                enabled: true,
                finite_position: true,
                min_y: Some(-100.0),
                max_stall_ms: None,
            },
            events: None,
            observed_ticks: 0,
            first_gameplay_position: None,
            last_gameplay_position: None,
            actions_seen: BTreeSet::new(),
            physicals_seen: BTreeSet::new(),
            last_focused_tick_at: None,
            last_dispatched_action_tick: None,
            finalized: false,
        };
        let now = Instant::now();
        harness
            .observe_tick(
                TickObservation {
                    sim_tick: 1,
                    frontend_tick: 0,
                    gameplay: true,
                    focused: true,
                    position: [0.0, 1.0, 0.0],
                    state_ids: Some((48, 1, 100)),
                },
                now,
            )
            .expect("valid tick passes");

        let nan_err = harness
            .observe_tick(
                TickObservation {
                    sim_tick: 2,
                    frontend_tick: 0,
                    gameplay: true,
                    focused: true,
                    position: [f32::NAN, 1.0, 0.0],
                    state_ids: Some((48, 1, 100)),
                },
                now,
            )
            .expect_err("NaN must fail");
        assert!(nan_err.contains("non-finite position"));

        let floor_err = harness
            .observe_tick(
                TickObservation {
                    sim_tick: 3,
                    frontend_tick: 0,
                    gameplay: true,
                    focused: true,
                    position: [0.0, -150.0, 0.0],
                    state_ids: Some((48, 1, 100)),
                },
                now,
            )
            .expect_err("fall below min_y must fail");
        assert!(floor_err.contains("fell below min_y"));
    }

    #[test]
    fn final_assertions_pass_and_fail_accurately() {
        let script = "
            max_ticks 2
            assert_min_ticks 2
            assert_action_seen 48
            assert_physical_seen 100
            assert_position_moved 2.0
        ";
        let scenario = parse_scenario(script).expect("parses");
        let mut harness = TestHarness {
            scenario: Some(scenario.clone()),
            interactive: None,
            invariants: InvariantConfig::default(),
            events: None,
            observed_ticks: 0,
            first_gameplay_position: None,
            last_gameplay_position: None,
            actions_seen: BTreeSet::new(),
            physicals_seen: BTreeSet::new(),
            last_focused_tick_at: None,
            last_dispatched_action_tick: None,
            finalized: false,
        };
        let now = Instant::now();
        harness
            .observe_tick(
                TickObservation {
                    sim_tick: 1,
                    frontend_tick: 0,
                    gameplay: true,
                    focused: true,
                    position: [0.0, 0.0, 0.0],
                    state_ids: Some((48, 0, 100)),
                },
                now,
            )
            .expect("tick 1");
        harness
            .observe_tick(
                TickObservation {
                    sim_tick: 2,
                    frontend_tick: 0,
                    gameplay: true,
                    focused: true,
                    position: [3.0, 0.0, 0.0],
                    state_ids: Some((48, 0, 100)),
                },
                now,
            )
            .expect("tick 2 passes assertions");

        let mut failing = TestHarness {
            scenario: Some(scenario),
            interactive: None,
            invariants: InvariantConfig::default(),
            events: None,
            observed_ticks: 0,
            first_gameplay_position: None,
            last_gameplay_position: None,
            actions_seen: BTreeSet::new(),
            physicals_seen: BTreeSet::new(),
            last_focused_tick_at: None,
            last_dispatched_action_tick: None,
            finalized: false,
        };
        failing
            .observe_tick(
                TickObservation {
                    sim_tick: 2,
                    frontend_tick: 0,
                    gameplay: true,
                    focused: true,
                    position: [0.0, 0.0, 0.0],
                    state_ids: Some((1, 0, 100)),
                },
                now,
            )
            .expect_err("missing action 48 must fail");
    }

    #[test]
    fn rejects_invalid_scenario_syntax() {
        assert!(parse_scenario("max_ticks 0").is_err());
        assert!(parse_scenario("pad 20..10 buttons=0x1000").is_err());
        assert!(parse_scenario("unknown_directive 123").is_err());
    }

    #[test]
    fn parses_interactive_command_and_formats_state_json() {
        let cmd = parse_interactive_command(
            "ticks 45\npad 0..10 buttons=0x1000 ry=-32000\ntext DeepSeek\nfullscreen\n",
        )
        .expect("interactive cmd parses");
        assert_eq!(cmd.ticks, 45);
        assert_eq!(cmd.pad_spans.len(), 1);
        assert_eq!(cmd.actions.len(), 2);
        let json = format_agent_state_json(
            3,
            "frame_000003.png",
            &AgentStateSnapshot {
                sim_tick: 120,
                observed_ticks: 180,
                gameplay: true,
                career_challenge: Some("m_1a_01_goto_slappys".to_owned()),
                position: [1.0, 2.0, 3.0],
                state_ids: Some((48, 2, 100)),
                ..Default::default()
            },
            None,
            42,
        );
        assert!(json.contains(r#""seq":3"#));
        assert!(json.contains(r#""frame":"frame_000003.png""#));
        assert!(json.contains(r#""recorded_frames":42"#));
        assert!(json.contains(r#""last_error":null"#));
        assert!(json.contains(r#""challenge":"m_1a_01_goto_slappys""#));
    }
}
