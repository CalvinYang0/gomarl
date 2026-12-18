import datetime
import os
import pprint
import time
import threading
import shutil
import torch as th
from types import SimpleNamespace as SN
from utils.logging import Logger
from utils.battle_trace import save_battle_trace, render_battle_trace
from utils.timehelper import time_left, time_str
from utils.value_diagnostics import ValueDiagnosticSummary, collect_value_diagnostics
from utils.hyper_obs_importance import HyperObsImportanceSession
from utils.battle_video import BattleVideoSession
from utils.policy_importance import PolicyImportanceSession
from utils.visualization_requirements import preflight_visualizations, record_visualization_inventory
from utils.mixer_state_refresh import extra_scheme as mixer_state_refresh_scheme
from os.path import dirname, abspath

from learners import REGISTRY as le_REGISTRY
from runners import REGISTRY as r_REGISTRY
from controllers import REGISTRY as mac_REGISTRY
from components.episode_buffer import ReplayBuffer
from components.transforms import OneHot

from smac.env import StarCraft2Env


def _safe_name(value):
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(value))


def _write_battle_trace_outputs(args, logger, trace):
    if trace is None:
        logger.console_logger.warning("Battle trace was requested but runner returned no trace.")
        return

    output_dir = getattr(args, "battle_trace_dir", "")
    if output_dir in [None, ""]:
        output_dir = os.path.join(args.local_results_path, "battle_traces", args.unique_token)
    prefix = _safe_name(trace.get("prefix", "battle_trace"))

    trace_path = save_battle_trace(trace, output_dir, prefix)
    paths = {"trace_json": trace_path}
    paths.update(
        render_battle_trace(
            trace,
            output_dir,
            prefix,
            frame_stride=int(getattr(args, "battle_trace_frame_stride", 4)),
            fps=int(getattr(args, "battle_trace_fps", 6)),
            make_video=bool(getattr(args, "battle_trace_make_video", True)),
            similarity_sample_size=int(getattr(args, "battle_trace_similarity_sample_size", 256)),
        )
    )

    logger.console_logger.info("Battle trace saved to {}".format(trace_path))
    if "video" in paths:
        logger.console_logger.info("Rendered trajectory video saved to {}".format(paths["video"]))
    elif bool(getattr(args, "battle_trace_make_video", True)):
        logger.console_logger.warning("No rendered trajectory video was produced for this trace.")
    if bool(getattr(args, "battle_trace_upload_wandb", True)):
        logger.log_battle_trace_media(paths, int(trace.get("t_env", 0)), fps=int(getattr(args, "battle_trace_fps", 6)))


def get_agent_own_state_size(env_args):
    sc_env = StarCraft2Env(**env_args)
    # qatten parameter setting (only use in qatten)
    return  4 + sc_env.shield_bits_ally + sc_env.unit_type_bits


def _training_behavior_force_open(args, collection_index):
    """Choose only the environment behaviour; learner forwards are unchanged."""
    mode = str(
        getattr(args, "clean_train_behavior_gate_mode", "masked")
    ).strip().lower()
    if mode == "masked":
        return False
    if mode == "full":
        return True
    if mode == "mixed":
        # Alternating complete rollout batches is exactly 1:1 when the worker
        # count is fixed. Start by placing clean/full data in replay.
        return int(collection_index) % 2 == 0
    raise ValueError(
        "clean_train_behavior_gate_mode must be masked, full, or mixed; got "
        + repr(mode)
    )


def _collect_training_batch(args, runner, collection_index):
    force_open = _training_behavior_force_open(args, collection_index)
    setter = getattr(runner.mac, "set_dynamic_branch_gate_force_open", None)
    if setter is None and force_open:
        raise RuntimeError(
            "Full-observation behaviour requires gate force-open support"
        )
    if setter is not None:
        setter(force_open)
    try:
        return runner.run(test_mode=False), force_open
    finally:
        # This intervention affects collection only. Learner masked/full paths
        # and the ordinary masked evaluation keep their configured semantics.
        if setter is not None:
            setter(False)

def run(_run, _config, _log):

    # check args sanity
    _config = args_sanity_check(_config, _log)

    args = SN(**_config)
    args.device = "cuda" if args.use_cuda else "cpu"

    # setup loggers
    logger = Logger(_log)

    _log.info("Experiment Parameters:")
    experiment_params = pprint.pformat(_config,
                                       indent=4,
                                       width=1)
    _log.info("\n\n" + experiment_params + "\n")

    # configure tensorboard logger
    unique_token = "{}__{}".format(args.name, datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    args.unique_token = unique_token
    if args.use_tensorboard:
        tb_logs_direc = os.path.join(dirname(dirname(dirname(abspath(__file__)))), "results", "tb_logs")
        tb_exp_direc = os.path.join(tb_logs_direc, "{}").format(unique_token)
        logger.setup_tb(tb_exp_direc)

    if args.use_wandb:
        logger.setup_wandb(
            _config,
            getattr(args, "wandb_team", None),
            getattr(args, "wandb_project", None),
            getattr(args, "wandb_mode", "offline"),
        )

    # sacred is on by default
    logger.setup_sacred(_run)

    # Run and train
    run_sequential(args=args, logger=logger)

    # Finish external logging
    logger.finish()

    # Clean up after finishing
    print("Exiting Main")

    print("Stopping all threads")
    for t in threading.enumerate():
        if t.name != "MainThread":
            print("Thread {} is alive! Is daemon: {}".format(t.name, t.daemon))
            t.join(timeout=1)
            print("Thread joined")

    print("Exiting script")

    # Making sure framework really exits
    os._exit(os.EX_OK)


def evaluate_sequential(args, runner):

    for _ in range(args.test_nepisode):
        runner.run(test_mode=True)

    _run_force_open_test(args, runner, args.test_nepisode)

    if args.save_replay:
        runner.save_replay()

    runner.close_env()


def _run_force_open_test(args, runner, n_test_runs, learner=None):
    """Evaluate the same checkpoint once more with the observation gate open."""
    if not bool(getattr(args, "clean_dual_gate_test", False)):
        return None
    if not hasattr(runner.mac, "set_dynamic_branch_gate_force_open"):
        raise RuntimeError(
            "clean_dual_gate_test requires a controller with force-open gate support"
        )
    if not hasattr(runner, "set_test_log_prefix"):
        raise RuntimeError(
            "clean_dual_gate_test requires a runner with test-prefix support"
        )

    runner.logger.console_logger.info(
        "Evaluating the same checkpoint with the observation gate forced open"
    )
    metric_keys = (
        "test_open_game_win_mean",
        "test_open_battle_won_mean",
    )
    previous_counts = {
        key: len(runner.logger.stats.get(key, ())) for key in metric_keys
    }
    runner.set_test_log_prefix("test_open_")
    runner.mac.set_dynamic_branch_gate_force_open(True)
    try:
        for _ in range(n_test_runs):
            runner.run(test_mode=True)
    finally:
        runner.mac.set_dynamic_branch_gate_force_open(False)
        runner.set_test_log_prefix("test_")

    open_win_rate = None
    for key in metric_keys:
        values = runner.logger.stats.get(key, ())
        if len(values) > previous_counts[key]:
            open_win_rate = float(values[-1][1])
            break
    if open_win_rate is None:
        raise RuntimeError(
            "Force-open evaluation did not log game_win or battle_won"
        )
    if learner is not None and hasattr(learner, "update_qme_open_win_rate"):
        learner.update_qme_open_win_rate(open_win_rate)
    return open_win_rate

def run_sequential(args, logger):

    if getattr(args, 'mixer_state_additive', False) and not getattr(args, 'mixer_state_noise', False):
        raise ValueError('Additive mode requires mixer_state_noise=True')
    if getattr(args, 'mixer_state_noise', False):
        from envs.starcraft_mixer_noise import configure_noise_env
        configure_noise_env(args)
    preflight_visualizations(args)
    # Init runner so we can get env info
    runner = r_REGISTRY[args.runner](args=args, logger=logger)

    # Set up schemes and groups here
    env_info = runner.get_env_info()
    args.n_agents = env_info["n_agents"]
    args.n_actions = env_info["n_actions"]
    args.state_shape = env_info["state_shape"]
    args.accumulated_episodes = getattr(args, "accumulated_episodes", None)

    if getattr(args, 'agent_own_state_size', False):
        args.agent_own_state_size = get_agent_own_state_size(args.env_args)

    # Default/Base scheme
    scheme = {
        "state": {"vshape": env_info["state_shape"]},
        "obs": {"vshape": env_info["obs_shape"], "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
        "avail_actions": {"vshape": (env_info["n_actions"],), "group": "agents", "dtype": th.int},
        "reward": {"vshape": (1,)},
        "terminated": {"vshape": (1,), "dtype": th.uint8},
    }
    scheme.update(mixer_state_refresh_scheme(args, env_info['state_shape'], env_info['episode_limit']))
    # Epsilon-greedy value learners do not produce policy probabilities.  Do
    # not reserve and sample a full [buffer, time, agent, action] float tensor
    # that will remain all-zero for the entire run.
    if bool(getattr(args, "save_probs", False)):
        scheme["probs"] = {
            "vshape": (env_info["n_actions"],),
            "group": "agents",
            "dtype": th.float,
        }
    if str(getattr(args, "clean_model_type", "")).endswith(
        "dual_branch_binary_concrete_adaptive_trajectory_parameter_likelihood_hypercond"
    ):
        scheme["trajectory_parameter_projection"] = {
            "vshape": (
                int(getattr(args, "clean_trajectory_parameter_projection_dim", 64)),
            ),
            "group": "agents",
            "dtype": th.float16,
        }
    groups = {
        "agents": args.n_agents
    }
    preprocess = {
        "actions": ("actions_onehot", [OneHot(out_dim=args.n_actions)])
    }

    buffer = ReplayBuffer(scheme, groups, args.buffer_size, env_info["episode_limit"] + 1,
                          preprocess=preprocess,
                          device="cpu" if args.buffer_cpu_only else args.device)
    # Setup multiagent controller here
    mac = mac_REGISTRY[args.mac](buffer.scheme, groups, args)

    # Give runner the scheme
    runner.setup(scheme=scheme, groups=groups, preprocess=preprocess, mac=mac)

    # Learner
    learner = le_REGISTRY[args.learner](mac, buffer.scheme, logger, args)

    if args.use_cuda:
        learner.cuda()

    if args.checkpoint_path != "":

        timesteps = []
        timestep_to_load = 0

        if not os.path.isdir(args.checkpoint_path):
            logger.console_logger.info("Checkpoint directiory {} doesn't exist".format(args.checkpoint_path))
            return

        # Go through all files in args.checkpoint_path
        for name in os.listdir(args.checkpoint_path):
            full_name = os.path.join(args.checkpoint_path, name)
            # Check if they are dirs the names of which are numbers
            if os.path.isdir(full_name) and name.isdigit():
                timesteps.append(int(name))

        if args.load_step == 0:
            # choose the max timestep
            timestep_to_load = max(timesteps)
        else:
            # choose the timestep closest to load_step
            timestep_to_load = min(timesteps, key=lambda x: abs(x - args.load_step))

        model_path = os.path.join(args.checkpoint_path, str(timestep_to_load))

        logger.console_logger.info("Loading model from {}".format(model_path))
        learner.load_models(model_path)
        runner.t_env = timestep_to_load

        if args.evaluate or args.save_replay:
            evaluate_sequential(args, runner)
            return

    # start training
    episode = 0
    last_test_T = -args.test_interval - 1
    last_value_diagnostics_T = -int(getattr(args, "test_value_diagnostics_interval", 100000))
    if getattr(args, "test_value_diagnostics", False):
        if int(args.test_value_diagnostics_interval) <= 0:
            raise ValueError("test_value_diagnostics_interval must be positive")
        if args.action_selector != "epsilon_greedy":
            raise ValueError("Value diagnostics currently require epsilon_greedy (zero exploration in tests)")
        if float(getattr(args, "test_noise", 0.0)) != 0.0:
            raise ValueError("Value calibration requires test_noise=0")
        if getattr(learner, "mixer", None) is None or getattr(learner, "relation_mixer_gate", None) is not None:
            raise ValueError("Value diagnostics currently support ungated QMIX/VDN baselines")
    last_log_T = 0
    hyper_obs_importance = HyperObsImportanceSession(args, mac, logger)
    policy_importance = PolicyImportanceSession(args, mac, logger)
    model_save_time = 0
    last_battle_trace_T = 0
    battle_videos = BattleVideoSession(args, logger)
    if (args.env == "sc2" and getattr(args, "test_visualizations_required", False)
            and not getattr(args, "disable_video_media", True) and not battle_videos.enabled):
        raise RuntimeError("Required SMAC battle videos unavailable; training has not started")
    test_video_written = False
    behavior_collection_index = 0
    behavior_full_collections = 0
    last_behavior_log_T = -int(args.learner_log_interval) - 1

    start_time = time.time()
    last_time = start_time
    learner_updates_per_collect = max(
        1, int(getattr(args, "learner_updates_per_collect", 1))
    )

    logger.console_logger.info("Beginning training for {} timesteps".format(args.t_max))
    logger.console_logger.info(
        "Rollout configuration: {} env workers, {} learner update(s) per collection".format(
            args.batch_size_run, learner_updates_per_collect
        )
    )

    while runner.t_env <= args.t_max:

        # Run for a whole episode at a time

        with th.no_grad():
            episode_batch, behavior_force_open = _collect_training_batch(
                args, runner, behavior_collection_index
            )
            buffer.insert_episode_batch(episode_batch)
        behavior_collection_index += 1
        behavior_full_collections += int(behavior_force_open)
        if runner.t_env - last_behavior_log_T >= args.learner_log_interval:
            logger.log_stat(
                "train_gate/behavior_full_fraction",
                behavior_full_collections / float(behavior_collection_index),
                runner.t_env,
            )
            logger.log_stat(
                "train_gate/behavior_force_open",
                float(behavior_force_open),
                runner.t_env,
            )
            last_behavior_log_T = runner.t_env

        if buffer.can_sample(args.batch_size):
            next_episode = episode + args.batch_size_run
            if args.accumulated_episodes and next_episode % args.accumulated_episodes != 0:
                continue

            # A larger rollout pool improves SC2 throughput. Repeat learner updates
            # so changing the number of environment workers does not silently reduce
            # the update-per-episode ratio of the original experiment setting.
            for _ in range(learner_updates_per_collect):
                episode_sample = buffer.sample(args.batch_size)

                # Truncate batch to only filled timesteps
                max_ep_t = episode_sample.max_t_filled()
                episode_sample = episode_sample[:, :max_ep_t]

                if episode_sample.device != args.device:
                    episode_sample.to(args.device)

                learner.train(episode_sample, runner.t_env, episode)
                del episode_sample

        # Execute test runs once in a while
        n_test_runs = max(1, args.test_nepisode // runner.batch_size)
        if (runner.t_env - last_test_T) / args.test_interval >= 1.0:

            logger.console_logger.info("t_env: {} / {}".format(runner.t_env, args.t_max))
            logger.console_logger.info("Estimated time left: {}. Time passed: {}".format(
                time_left(last_time, last_test_T, runner.t_env, args.t_max), time_str(time.time() - start_time)))
            last_time = time.time()

            last_test_T = runner.t_env
            trace_interval = int(getattr(args, "battle_trace_interval", 1000000))
            if trace_interval > 0:
                trace_interval = max(100000, trace_interval)
            trace_due = (
                trace_interval > 0
                and runner.t_env - last_battle_trace_T >= trace_interval
            )
            save_periodic_trace = bool(getattr(args, "save_battle_trace", False))
            save_one_test_video = (
                bool(getattr(args, "wandb_test_trajectory_video", False))
                and bool(getattr(args, "use_wandb", False))
                and not test_video_written
            )
            should_trace = (
                trace_due
                and (save_periodic_trace or save_one_test_video)
                and hasattr(runner, "request_battle_trace")
            )
            trace_prefix = None
            if should_trace:
                map_name = getattr(args, "env_args", {}).get("map_name", getattr(args, "env", "env"))
                trace_prefix = "{}_{}_t{}".format(args.name, map_name, runner.t_env)
                logger.console_logger.info("Collecting battle trace at t_env={}".format(runner.t_env))

            battle_videos.begin(runner.t_env)
            battle_videos.due = battle_videos.active
            hyper_obs_importance.begin(runner.t_env)
            policy_importance.begin(runner.t_env)
            value_summary = None
            if (getattr(args, "test_value_diagnostics", False)
                    and runner.t_env - last_value_diagnostics_T >= args.test_value_diagnostics_interval):
                value_summary = ValueDiagnosticSummary()
            for test_run_idx in range(n_test_runs):
                battle_videos.request(runner)
                if should_trace and test_run_idx == 0:
                    runner.request_battle_trace(prefix=trace_prefix, t_env=runner.t_env)
                test_batch = runner.run(test_mode=True)
                hyper_obs_importance.consume(test_batch)
                policy_importance.consume(test_batch)
                if value_summary is not None:
                    collect_value_diagnostics(mac, learner.mixer, test_batch, args.gamma, value_summary)
                battle_videos.consume(runner)
                if should_trace and test_run_idx == 0:
                    _write_battle_trace_outputs(args, logger, runner.pop_battle_trace())
                    last_battle_trace_T = runner.t_env
                    if save_one_test_video:
                        test_video_written = True

            battle_videos.finish()
            hyper_obs_importance.finish()
            policy_importance.finish()
            record_visualization_inventory(args, logger, battle_videos, policy_importance, hyper_obs_importance)
            if value_summary is not None:
                value_summary.log(logger, runner.t_env)
                last_value_diagnostics_T = runner.t_env
            _run_force_open_test(args, runner, n_test_runs, learner=learner)

        if args.save_model and (runner.t_env - model_save_time >= args.save_model_interval or model_save_time == 0):
            model_save_time = runner.t_env
            save_path = os.path.join(args.local_results_path, "models", args.unique_token, str(runner.t_env))
            #"results/models/{}".format(unique_token)
            os.makedirs(save_path, exist_ok=True)
            logger.console_logger.info("Saving models to {}".format(save_path))

            # learner should handle saving/loading -- delegate actor save/load to mac,
            # use appropriate filenames to do critics, optimizer states
            learner.save_models(save_path)

            if args.use_wandb and args.wandb_save_model:
                wandb_save_dir = os.path.join(logger.wandb.dir, "models", args.unique_token, str(runner.t_env))
                os.makedirs(wandb_save_dir, exist_ok=True)
                for file_name in os.listdir(save_path):
                    shutil.copyfile(
                        os.path.join(save_path, file_name),
                        os.path.join(wandb_save_dir, file_name),
                    )

        episode += args.batch_size_run

        if (runner.t_env - last_log_T) >= args.log_interval:
            logger.log_stat("episode", episode, runner.t_env)
            logger.print_recent_stats()
            last_log_T = runner.t_env

    runner.close_env()
    logger.console_logger.info("Finished Training")


def args_sanity_check(config, _log):

    # Apply after all suite/CLI flags have been merged. Old suites explicitly
    # enable videos; changing only default.yaml would not disable those runs.
    from utils.video_media_policy import apply_video_media_policy
    apply_video_media_policy(config)

    # set CUDA flags
    # config["use_cuda"] = True # Use cuda whenever possible!
    if config["use_cuda"] and not th.cuda.is_available():
        config["use_cuda"] = False
        _log.warning("CUDA flag use_cuda was switched OFF automatically because no CUDA devices are available!")

    if config["test_nepisode"] < config["batch_size_run"]:
        config["test_nepisode"] = config["batch_size_run"]
    else:
        config["test_nepisode"] = (config["test_nepisode"]//config["batch_size_run"]) * config["batch_size_run"]

    return config
    if getattr(args, 'mixer_noise_profile', 'uniform') != 'uniform' and not getattr(args, 'mixer_state_noise', False):
        raise ValueError('Noise profiles require mixer_state_noise=True')
