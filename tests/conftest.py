"""Require the baseline model and guard checks on full CI runs."""

import pytest


REQUIRED = {
    "tests/test_repo_archives.py::test_archives_only_never_extracts_even_when_complete",
    "tests/test_repo_archives.py::test_four_parallel_zips_before_any_unpack",
    "tests/test_repo_archives.py::test_one_404_blocks_every_extraction_until_recovered",
    "tests/test_repo_archives.py::test_same_archive_and_repo_names_have_independent_verified_trees",
    "tests/test_repo_archives.py::test_low_space_and_partial_download_do_not_consume_a_job",
    "tests/test_repo_archives.py::test_resume_after_stop_retains_source_and_matches_the_index",
    "tests/test_binding_exact.py::test_old_training_path_agrees_on_all_parameters_without_advancing_weights_or_rng",
    "tests/test_binding_exact.py::test_saved_audit_covers_every_initialization_and_checkpoint_in_the_original_report",
    "tests/test_binding_forcing.py::test_forcing_future_is_invisible_at_every_layer_and_teacher_is_unchanged",
    "tests/test_binding_forcing.py::test_weighted_soft_targets_follow_code_direction_and_ignore_forbidden_ids",
    "tests/test_binding_forcing.py::test_forcing_archive_recounts_all_teachers_without_weights",
    "tests/test_routing_step.py::test_both_learning_rates_reach_the_right_model_and_records",
    "tests/test_routing_step.py::test_actual_adamw_step_and_checkpoint_identity",
    "tests/test_routing_step.py::test_step_check_needs_all_three_pairs_and_both_splits",
    "tests/test_cross_routing.py::test_compare_preserves_cell_identity_through_the_trace",
    "tests/test_cross_routing.py::test_orthogonal_components_for_pure_and_mixed_tables",
    "tests/test_cross_routing.py::test_new_cells_are_paired_by_both_seeds_and_checked_individually",
    "tests/test_cross_routing.py::test_cross_matches_row_column_and_the_full_diagonal",
    "tests/test_cross_routing.py::test_pinned_routing_archive_and_corruption_guard",
    "tests/test_binding_cross.py::test_crossed_inputs_replay_the_column_and_keep_the_row",
    "tests/test_binding_cross.py::test_crossed_checkpoint_rejects_wrong_noise_even_with_correct_metadata",
    "tests/test_binding_cross.py::test_noise_override_is_limited_to_the_varied_ce_design",
    "tests/test_compare_routing.py::test_pair_switch_requires_both_questions_and_four_requires_both_orders",
    "tests/test_compare_routing.py::test_hidden_control_rejects_changed_noise_or_dependence_on_question",
    "tests/test_compare_routing.py::test_gate_checks_every_split_and_seed_without_rounding",
    "tests/test_compare_routing.py::test_native_prediction_and_hidden_sampler_on_untrained_cpu",
    "tests/test_binding_routing.py::test_route_labels_use_visible_keys_not_letters_or_clean_answers",
    "tests/test_binding_routing.py::test_route_penalty_derivative_and_mixed_denominator",
    "tests/test_binding_routing.py::test_route_backward_matches_whole_block_independent_rope",
    "tests/test_binding_routing.py::test_route_checkpoint_and_exact_zero_control",
    "tests/test_audit_binding_bridge.py::test_posterior_adjusts_both_current_ids_and_resets_for_each_triple",
    "tests/test_audit_binding_bridge.py::test_raw_paths_are_replayed_before_a_paired_comparison",
    "tests/test_binding_attention.py::test_qbp_times_position_produces_pure_binding_and_partial_head_cancellation",
    "tests/test_binding_attention.py::test_route_requires_two_questions_and_one_fixed_head",
    "tests/test_binding_attention.py::test_rms_ordered_ratios_and_zero_denominators",
    "tests/test_audit_attention.py::test_two_heads_reconstruct_sdpa_rope_and_both_window_positions",
    "tests/test_audit_attention.py::test_precision_replays_only_initial_held_records",
    "tests/test_audit_signal.py::test_replay_checks_the_double_copy_with_real_rmsnorm",
    "tests/test_binding_signal.py::test_contrasts_project_after_example_wise_rms_with_signed_branch_cancellation",
    "tests/test_binding_signal.py::test_bound_changes_only_qb_and_keeps_the_strict_tie",
    "tests/test_binding_signal.py::test_weighted_alignment_uses_each_pairs_width_and_cancels_within_windows",
    "tests/test_audit_signal.py::test_hooks_keep_original_slot_and_reject_invisible_leaks_even_with_equal_logits",
    "tests/test_binding_factors.py::test_all_eight_contrasts_reconstruct_an_asymmetric_cube",
    "tests/test_binding_factors.py::test_switch_requires_the_correct_sign_in_both_orders_and_the_full_winner",
    "tests/test_audit_factors.py::test_origins_deduplicate_both_ids_and_recover_the_archived_orientation",
    "tests/test_audit_factors.py::test_first_call_uses_opposite_signs_for_the_two_legacy_margins",
    "tests/test_onset.py::test_first_entry_uses_either_question_and_includes_last_transition",
    "tests/test_onset.py::test_unseen_letters_share_a_denominator_and_keep_their_order",
    "tests/test_audit_onset.py::test_onset_replays_every_transition_and_uses_original_slot",
    "tests/test_audit_observation.py::test_natural_hit_uses_the_conflicting_row_and_only_changes_the_first_token",
    "tests/test_observation.py::test_observation_effect_distinguishes_copy_key_bias_and_ties",
    "tests/test_observation.py::test_kernel_bonus_matches_the_reverse_rule_for_every_call",
    "tests/test_compare_choice.py::test_choice_separates_reduced_bias_from_switching",
    "tests/test_binding_choice.py::test_choice_penalty_has_the_exact_value_and_gradient",
    "tests/test_binding_choice.py::test_choice_update_matches_manual_ce_on_mixed_microbatches",
    "tests/test_binding_readout.py::test_readout_reconstructs_the_change_of_rms_scale",
    "tests/test_binding_control.py::test_binding_control_matches_singles_and_target_frequencies",
    "tests/test_binding_path.py::test_question_path_is_checked_at_the_answer_slot",
    "tests/test_audit_binding.py::test_pair_decomposition_and_strict_query_switch",
    "tests/test_binding_schedule.py::test_cycle_and_common_holdout_are_balanced",
    "tests/test_binding.py::test_binding_splits_isolate_roles_and_balance_keys",
    "tests/test_memory_grid.py::test_grid_reserves_groups_and_changes_one_factor",
    "tests/test_memory_transfer.py::test_transfer_conditions_change_one_factor_and_preserve_batch_slots",
    "tests/test_memory_loss.py::test_ce_matches_clean_tokens_and_gradients_at_every_answer_position",
    "tests/test_memory_noise.py::test_shared_draw_keeps_each_clean_token_and_preserves_control_stream",
    "tests/test_memory_order.py::test_order_moves_only_memory_and_leaves_targets_and_draws_unchanged",
    "tests/test_diagnose.py::test_budgets_share_the_initial_noise_and_replay_the_original_eight_steps",
    "tests/test_sft.py::test_noomo_all_eight_preserve_role_boundary_and_json",
    "tests/test_training.py::test_toy8_cli_uses_the_full_vocabulary_and_all_examples",
    "tests/test_uniform.py::test_gidd_loss_matches_scalar_including_unchanged_tokens",
    "tests/test_compare_diffusion.py::test_e0_comparison_cli_outputs_four_independent_runs",
    "tests/test_diffusion_batch.py::test_e0_memorizes_four_pairs_and_can_resume",
    "tests/test_save_model_config.py::"
    "test_save_model_config_writes_config_to_output_dir_and_checkpoint_dir",
    "tests/test_guard_dangerous_command.py::HookSettingsTests::"
    "test_guard_runs_for_bash_and_powershell_tools",
    "tests/test_guard_dangerous_command.py::GuardDangerousCommandTests::"
    "test_blocks_known_destructive_git_and_shell_commands",
}


def pytest_addoption(parser):
    parser.addoption(
        "--require-core-tests", action="store_true",
        help="Fail full-suite collection if a required baseline test is missing.",
    )


def pytest_collection_finish(session):
    if session.testsfailed or not session.config.getoption("--require-core-tests"):
        return
    missing = REQUIRED.difference(item.nodeid for item in session.items)
    if missing:
        raise pytest.UsageError("Missing required tests: " + ", ".join(sorted(missing)))
