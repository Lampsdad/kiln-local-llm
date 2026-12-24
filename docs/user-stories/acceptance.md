# Acceptance stories

What kiln promises, as stories with criteria a person could check. The
criteria come from the [README](../../README.md), the
[reference](../reference.md) and [clients.md](../clients.md). Each names
the test that checks it, or says it was checked by hand.

- **Tests** run every command through the real `./kiln.sh`, with stand-ins
  for the GPU, GitHub, Hugging Face, llama-server and cloudflared. Area A is
  [`test_story_a.py`](../../.github/scripts/test_story_a.py), area B
  [`test_story_b.py`](../../.github/scripts/test_story_b.py); a test from
  another file has that file's name in front.
- **By hand** means the same stand-ins, driven by a throwaway script, on
  Fedora Linux: on 2026-12-22 with v1.4.2, and again on 2026-12-23 with the
  changes under [Unreleased](../CHANGELOG.md#unreleased).
- **Area C** ran on a real RTX 5090 on 2026-12-22, with v1.4.2, and again
  on 2026-12-23 with the changes. The figures are the first run's unless
  the row says "now".

Last run: 2026-12-23, Fedora Linux, Python 3.14. All 129 tests of the two
story files passed, and so did the tests named from other files. **Fixed**
marks a criterion that failed on v1.4.2: its test failed there and passes
now. macOS and Windows were not run by hand; CI runs the story tests on
Linux and macOS, and `kiln.bat` has tests of its own.

```bash
cd .github/scripts
python3 -m unittest test_story_a test_story_b      # about a minute
python3 -m unittest test_story_b.Switching         # one group
```

## A. Getting going and housekeeping

### A1. First run

As someone who has just cloned kiln, I want to do what it says next until a model answers, so that I need no guide.

| # | Criterion | Checked by | Result |
|---|---|---|---|
| 1 | From a bare clone on a 12 GB card, each `Next:` in turn is setup, get, start, once each, and the model then answers with my key | FirstRun.test_following_next_from_a_bare_clone_ends_with_a_model_that_answers | Pass |
| 2 | A start prints the tunnel URL and the key; `stop` ends both | FirstRun.test_start_prints_the_tunnel_address_and_the_key_for_cursor | Pass |
| 3 | Bare `kiln` with no terminal gives a reason and the board | FirstRun.test_kiln_with_no_command_and_no_terminal_prints_the_board | Pass |
| 4 | A start without llama.cpp names `setup` | FirstRun.test_start_before_setup_names_setup | Pass |
| 5 | A start with nothing downloaded names this card's model | FirstRun.test_start_before_get_points_at_the_model_for_this_card | **Fixed**: it named the 27B on every card |
| 6 | Ctrl+C while the model loads leaves nothing running | FirstRun.test_ctrl_c_while_the_model_loads_leaves_nothing_running | Pass |
| 7 | An empty weights file is named on the board and replaced by `get` | FirstRun.test_the_board_names_an_empty_file_and_get_replaces_it | Pass |
| 8 | A start with only an empty 9B file names that file | FirstRun.test_start_names_a_file_a_full_disk_left_empty | **Fixed**: as 5 |
| 9 | With another program on the port, a start refuses and says so | test_story_b.Starting.test_a_port_another_program_holds_is_left_to_it | Pass |

### A2. Setup and PATH

As a newcomer, I want one setup command that leaves kiln on my PATH, so that I can type `kiln` anywhere, and take it off again.

| # | Criterion | Checked by | Result |
|---|---|---|---|
| 1 | On NVIDIA, setup installs the CUDA build and its runtime, and `kiln` works from `/` | SetUp.test_setup_installs_the_cuda_build_and_kiln_works_from_any_folder | Pass |
| 2 | Without nvidia-smi it installs the Vulkan build | SetUp.test_without_an_nvidia_card_setup_takes_the_vulkan_build | Pass |
| 3 | A second setup downloads nothing | SetUp.test_setup_again_downloads_nothing | Pass |
| 4 | With no network it fails, and the board still asks for setup | SetUp.test_setup_offline_fails_and_the_board_still_asks_for_it | Pass |
| 5 | The board sees the cloudflared that setup has just installed | SetUp.test_the_board_sees_the_cloudflared_setup_just_installed | **Fixed**: it said "not installed" until `~/.local/bin` was on PATH |
| 6 | `path --remove` takes the link away; a second time there is nothing to do | SetUp.test_path_remove_undoes_path | Pass |
| 7 | Someone else's `kiln` in that folder is left alone | SetUp.test_path_leaves_someone_elses_kiln_alone | Pass |
| 8 | Ctrl+C during the llama.cpp download, in setup or update, leaves `llama-bin/` as it was and no staging folder | by hand, 2026-12-22 and 2026-12-23 | Pass |

### A3. What my GPU can run

As the owner of some card, I want to know what it can run before I download it, so that I do not fetch 30 GB for nothing.

| # | Criterion | Checked by | Result |
|---|---|---|---|
| 1 | 12, 16, 24, 32 and 48 GB cards get the model, quant, MTP, vision and context in the README's table; a model in bold there, by name | Hardware.test_each_card_gets_what_the_readme_table_says | Pass |
| 2 | An 8 GB card gets the 4B distill | Hardware.test_an_8_gb_card_gets_the_4b | Pass |
| 3 | An AMD card of 48 GB gets the 27B, not Qwen4 | Hardware.test_an_amd_card_of_48_gb_gets_the_27b | Pass |
| 4 | A 64 GB Mac (simulated) gets the 27B | Hardware.test_a_mac_with_64_gb_gets_the_27b | Pass |
| 5 | `get --dry-run` lists the size `hardware` gave | Hardware.test_get_downloads_exactly_what_hardware_said | Pass |
| 6 | `KILN_MIN_CTX=32K` on 24 GB buys a better quant | Hardware.test_a_lower_context_bar_buys_a_better_quant | Pass |
| 7 | With no GPU, `hardware` promises no download it did not name | Hardware.test_with_no_gpu_it_does_not_promise_a_download_it_did_not_name | **Fixed**: it said "no fit", then that `get` "downloads exactly this" |
| 8 | With no model named, 32 and 48 GB cards get the default the README names under the table | Hardware.test_big_cards_get_the_default_the_readme_names | Pass |

### A4. Downloading

As someone on a slow line, I want to see a download before it starts and to be able to stop it, so that nothing is fetched by surprise.

| # | Criterion | Checked by | Result |
|---|---|---|---|
| 1 | On 32 GB, `get` brings all three parts, the head and the projector | Get.test_get_fetches_every_file_of_the_pick | Pass |
| 2 | A dry run installs, upgrades and fetches nothing, with an old llama.cpp too | Get.test_a_dry_run_changes_nothing_and_upgrades_nothing | Pass |
| 3 | `n` at the question downloads nothing | Get.test_no_at_the_question_downloads_nothing | Pass |
| 4 | So does Ctrl+D | Get.test_ctrl_d_at_the_question_downloads_nothing | **Fixed**: it started the download |
| 5 | `--yes` asks nothing | Get.test_yes_does_not_ask | Pass |
| 6 | `get both` fetches the shared head and projector once; a second run skips everything | Get.test_both_fetches_the_shared_head_and_projector_once | Pass |
| 7 | After Ctrl+C, the next `get` goes on from there (kiln's half; the resuming is huggingface_hub's) | Get.test_ctrl_c_stops_a_download_and_the_next_get_resumes_it | Pass |
| 8 | Too little room is said before the question | Get.test_too_little_room_is_said_before_the_question | Pass |
| 9 | `get both` says when there is room for only one | Get.test_both_says_when_there_is_room_for_only_one | **Fixed**: each was compared with the same free space |
| 10 | Declining the llama.cpp upgrade changes nothing | Get.test_an_old_llama_cpp_is_left_alone_when_the_upgrade_is_declined | Pass |
| 11 | With `--yes` an old llama.cpp is upgraded and kept by its number, and the download goes on | Get.test_an_old_llama_cpp_is_upgraded_and_kept_by_its_number | Pass |
| 12 | When the upgrade fails, nothing is downloaded | Get.test_a_failed_upgrade_downloads_nothing | Pass |
| 13 | A build that cannot be read is a warning, not a stop | Get.test_a_build_that_cannot_be_read_is_a_warning_not_a_stop | Pass |
| 14 | With no network it fails in words | Get.test_an_offline_download_fails_in_words | **Fixed**: it ended in a traceback |
| 15 | Naming the 27B on 8 GB says it does not fit | Get.test_a_card_too_small_for_the_named_model_is_told_so | **Fixed**: it said the GPU could not be sized |
| 16 | A typo, two models or a quant the model lacks is refused with the right names | Get.test_a_typo_is_refused_with_the_names_there_are | Pass |

### A5. My own default

As someone with several models, I want one of them to be mine, so that `kiln start` runs it without a name.

| # | Criterion | Checked by | Result |
|---|---|---|---|
| 1 | A bare start runs the default, a named model still wins, and `none` restores kiln's order | Default.test_start_runs_the_default_and_none_goes_back_to_kilns_order | Pass |
| 2 | While the default is not on disk, a start runs what is | Default.test_a_default_waits_for_its_download | Pass |
| 3 | An unknown name changes nothing | Default.test_an_unknown_default_changes_nothing | Pass |
| 4 | `--no-mtp` leaves the head out, and the message does not blame a missing one | Default.test_no_mtp_is_not_blamed_on_a_missing_head | **Fixed**: it said "no MTP head for this build" |

### A6. Removing and reclaiming

As someone short of disk, I want to see what goes and to have the space back, so that I delete the right files.

| # | Criterion | Checked by | Result |
|---|---|---|---|
| 1 | A dry run lists the files and deletes none | Remove.test_a_dry_run_lists_the_files_and_deletes_none | Pass |
| 2 | Enter, `n`, Ctrl+D, Ctrl+C or nobody to ask deletes nothing | Remove.test_anything_but_yes_deletes_nothing | Pass |
| 3 | A head two builds share stays until the second goes | Remove.test_a_head_the_other_build_uses_stays_until_that_goes_too | Pass |
| 4 | A hard link elsewhere is listed; `--yes` stops, and yes at a terminal deletes both names | Remove.test_hard_links_are_listed_and_go_with_the_file | Pass |
| 5 | With a link kiln cannot find, it says how much stays in use and exits 1 | test_tools.RemoveHardLinks.test_a_name_it_cannot_find_is_said | Pass |
| 6 | The model being served is refused, after a key rotate too; its preview and other models work | Remove.test_the_model_being_served_is_refused_but_can_be_previewed | Pass |
| 7 | So is any model while one is loading | test_tools.Serving.test_only_a_server_that_may_hold_the_files_stops_it | Pass |
| 8 | What a stopped split download left can still be resumed | Remove.test_what_a_stopped_download_left_can_still_be_resumed | Pass |
| 9 | `clean` deletes only superseded files, and only for `DELETE` | Remove.test_clean_deletes_only_superseded_files_and_only_for_DELETE | Pass |

### A7. The key

As someone whose server is on a public URL, I want to see, change and choose the key, so that only I can use it.

| # | Criterion | Checked by | Result |
|---|---|---|---|
| 1 | `key show` makes one key, keeps it and locks its file to me; the board hides it | Key.test_show_makes_one_key_and_keeps_it_private | Pass |
| 2 | `key rotate` makes a new key and says to restart the server | Key.test_rotate_makes_a_new_key_and_says_when_it_counts | **Fixed**: no word on the restart |
| 3 | One line of plain ASCII in quotes is stored as typed | Key.test_set_stores_the_line_as_typed | Pass |
| 4 | Nothing, an empty value, two lines, a letter outside ASCII or a space at either end is refused | Key.test_set_refuses_what_is_not_one_key | Pass; the last two are new since v1.4.2, which stored keys its own requests could not use |
| 5 | A passphrase without quotes is not cut to its first word | Key.test_a_passphrase_without_quotes_is_not_cut_to_its_first_word | **Fixed**: it stored the first word |

### A8. Updating llama.cpp

As someone a new llama.cpp has made slower, I want to update it and go back, so that trying the newest costs nothing.

| # | Criterion | Checked by | Result |
|---|---|---|---|
| 1 | The old build is kept by number, with the line that goes back; a second update downloads nothing | Update.test_update_keeps_the_old_build_by_its_number | Pass |
| 2 | The newest build with a library gone is repaired | Update.test_update_repairs_the_newest_build_when_a_library_has_gone | Pass |
| 3 | With no network, nothing changes | Update.test_an_update_that_cannot_download_changes_nothing | Pass |
| 4 | A model being served keeps running through the update | by hand, 2026-12-22 and 2026-12-23 | Pass |
| 5 | `optimize --restore` swaps back a build that worked | test_story_b.Builds.test_restore_brings_back_the_older_build_that_worked | Pass |

### A9. Updating kiln

As someone who installed kiln weeks ago, I want to move to the newest release and nothing else, so that my files are safe.

| # | Criterion | Checked by | Result |
|---|---|---|---|
| 1 | `--check` only says so; the update stops at the newest tag and keeps models and key | SelfUpdate.test_it_moves_to_the_newest_release_and_keeps_my_files | Pass |
| 2 | `--main` is followed until `--release` | SelfUpdate.test_main_is_followed_until_release_switches_back | Pass |
| 3 | Local edits, own commits or another branch: nothing changes, and it says why | SelfUpdate.test_my_edits_my_commits_and_my_branch_are_left_alone | Pass |
| 4 | Offline it fails, and the board still prints | SelfUpdate.test_offline_it_fails_and_the_board_still_comes | Pass |
| 5 | The board offers a new release, unless told not to ask | SelfUpdate.test_the_board_offers_a_new_release_unless_told_not_to_ask | Pass |
| 6 | A copy without git history says to clone | test_selfupdate.RefusalTest.test_not_a_clone | Pass |

### A10. Turning features off

As someone who wants only part of kiln, I want to turn the rest off and find out how to turn it back on.

| # | Criterion | Checked by | Result |
|---|---|---|---|
| 1 | With no settings, every feature but the judge is on | Features.test_everything_is_on_but_the_judge | Pass |
| 2 | A command of a feature that is off names the `enable` command; with `tui` off, bare kiln is the board | Features.test_each_command_of_a_feature_that_is_off_says_how_to_turn_it_on | Pass |
| 3 | `bench` stays on while `tui` needs it, and says so | Features.test_a_feature_another_one_needs_stays_on | Pass |
| 4 | Turning the tunnel off closes it, the server stays, and the next start opens none | Features.test_turning_the_tunnel_off_closes_it_and_the_next_start_opens_none | Pass |
| 5 | A `config.json` kiln cannot read is named once and the defaults hold | Features.test_a_settings_file_kiln_cannot_read_is_named_and_the_defaults_hold | Pass |
| 6 | With `selfupdate` off, `kiln self-update` still works when typed | by hand, 2026-12-22 and 2026-12-23 | Pass |
| 7 | `clients` and `selfupdate` turn off and on (what `clients` off changes at a start was not tried) | by hand, 2026-12-22 and 2026-12-23 | Pass |

### A11. An impatient newcomer

As an impatient newcomer, I want typos and `--help` to do no harm.

| # | Criterion | Checked by | Result |
|---|---|---|---|
| 1 | `help` has every command in the README's table | Help.test_help_has_every_command_the_readme_lists | Pass |
| 2 | A typo is named and changes nothing | Help.test_an_unknown_command_is_named_and_does_nothing | Pass |
| 3 | `--help` after a command does not run it | Help.test_help_after_a_command_does_not_run_it | Pass |
| 4 | `stop`, `switch`, `share`, `optimize`, `bench`, `judge` or `cursor` typed first says what is missing | by hand, 2026-12-22 and 2026-12-23 | Pass |

## B. Daily use

### B1. Start a model

As a developer with a GPU, I want one command to serve the best model I have, so that my editor can use it.

| # | Criterion | Checked by | Result |
|---|---|---|---|
| 1 | A bare start serves the best model on disk | Starting.test_a_bare_start_runs_the_best_model_on_disk | Pass |
| 2 | Or my default | Starting.test_a_default_model_is_what_a_bare_start_runs | Pass |
| 3 | A named model is the one served | test_story_a.Default.test_start_runs_the_default_and_none_goes_back_to_kilns_order | Pass |
| 4 | `--no-mtp` leaves the head out and the window grows | Starting.test_no_mtp_trades_the_head_for_a_larger_window | Pass |
| 5 | `QUANT=` picks the file | Starting.test_quant_picks_the_file_to_load | Pass |
| 6 | Starting a model that is not on disk leaves the served one alone | WhileServing.test_a_missing_model_leaves_the_served_one_alone | Pass |
| 7 | A missing quant names the command that gets that quant | Starting.test_a_missing_quant_names_the_command_that_gets_that_quant | **Fixed**: the command fetched another quant |
| 8 | `--no-mtp` is not told that the head is missing | Starting.test_no_mtp_is_not_told_that_the_head_is_missing | **Fixed**: as A5.4 |
| 9 | With nothing on disk, start names `get`, and so does the board | test_story_a.FirstRun.test_start_before_get_points_at_the_model_for_this_card, test_story_a.FirstRun.test_following_next_from_a_bare_clone_ends_with_a_model_that_answers | Pass |
| 10 | Another program on the port is left to it, and nothing is launched | Starting.test_a_port_another_program_holds_is_left_to_it | Pass |
| 11 | A model that crashes on load ends the start after one try, with no tunnel | Starting.test_a_model_that_crashes_on_load_ends_the_start | Pass |
| 12 | Out of memory: smaller windows are tried, and the one that worked is remembered | Starting.test_out_of_memory_tries_smaller_windows_and_remembers_the_one_that_worked | Pass |
| 13 | It gives up after two smaller windows | Starting.test_out_of_memory_gives_up_after_two_smaller_windows | Pass |
| 14 | Memory other apps hold makes the window smaller | Starting.test_memory_other_apps_hold_makes_the_window_smaller | Pass |
| 15 | `KILN_NO_OPTIMIZE=1` means no retry | test_optimize.Launcher.test_old_log_unrelated_error_and_opt_out | Pass |
| 16 | A request with no key or a wrong one gets 401, and the key file is the owner's alone | WhileServing.test_a_request_without_the_key_is_refused, WhileServing.test_the_key_file_is_the_owners_alone | Pass |

### B2. Stop

As a user who needs the GPU back, I want stop to end all of kiln and nothing else, so that nothing stays public or in memory.

| # | Criterion | Checked by | Result |
|---|---|---|---|
| 1 | kiln's server and tunnel end; another program's cloudflared stays | Stopping.test_stop_ends_kilns_server_and_tunnel_and_no_one_elses | Pass |
| 2 | With nothing running it says so and exits 0 | Stopping.test_stopping_twice_says_nothing_was_running | Pass |
| 3 | A server that ignores the request to stop is still ended | test_server.OnlyOurs.test_stop_kills_one_that_ignores_term | Pass |
| 4 | `stop --help` stops nothing | test_story_a.Help.test_help_after_a_command_does_not_run_it | Pass |

### B3. Status while serving

As a user, I want one board that says what is up and what to do next, so that I can find out why my editor is silent.

| # | Criterion | Checked by | Result |
|---|---|---|---|
| 1 | It says running and shows only the ends of the key | WhileServing.test_status_says_it_is_running_and_hides_the_key | Pass |
| 2 | After a refused tunnel, with Cursor set up, it says so and to start again | test_features.Next.test_cursor_s_hints | Pass |
| 3 | It does not say Cursor follows a tunnel that is not there | Checking.test_status_does_not_say_cursor_follows_a_tunnel_that_is_not_there | **Fixed**: it said so with `KILN_NO_TUNNEL=1`, or after cloudflared died |

### B4. The tunnel

As a Cursor user, I want a public address only while my model answers behind it, so that I am never exposed for nothing.

| # | Criterion | Checked by | Result |
|---|---|---|---|
| 1 | A start prints the public address and the key | WhileServing.test_start_prints_the_public_address_and_the_key | Pass |
| 2 | `KILN_NO_TUNNEL=1` runs no cloudflared | Starting.test_no_tunnel_means_no_public_address | Pass |
| 3 | When the server dies by itself, the tunnel closes and Cursor gets its own settings back | Stopping.test_the_tunnel_closes_when_the_server_dies_by_itself, test_server.RealStart.test_a_crash_closes_the_tunnel_and_unhooks_cursor | Pass |
| 4 | The tunnel closes the same way after a switch | by hand, 2026-12-22 and 2026-12-23 | Pass, 6 s after the server died |
| 5 | When Cloudflare refuses, the model is up locally, with a warning | Starting.test_a_refused_tunnel_is_not_called_public | Pass |
| 6 | And kiln does not go on to call the tunnel public | Starting.test_a_refused_tunnel_is_not_called_public | **Fixed**: it did on Fedora and macOS |
| 7 | Turning the feature off closes a tunnel that is up, and the next start opens none | test_story_a.Features.test_turning_the_tunnel_off_closes_it_and_the_next_start_opens_none | Pass |

### B5. Switch

As a user in the middle of work, I want to change the model without new settings in my tools, so that I can carry on.

| # | Criterion | Checked by | Result |
|---|---|---|---|
| 1 | Address, key, port and tunnel process stay the same | Switching.test_the_address_and_the_key_stay | Pass |
| 2 | With no name it lists the models and marks the served one | WhileServing.test_switch_lists_the_models_and_marks_the_served_one | Pass |
| 3 | `--back` returns to the quant and draft setting before | Switching.test_back_returns_to_the_quant_and_draft_setting_before | Pass |
| 4 | It waits for a reply in progress | Switching.test_it_waits_for_a_reply_in_progress | Pass |
| 5 | When the wait runs out, nothing changes and it exits 1 | WhileServing.test_a_busy_model_is_kept_when_the_wait_runs_out | Pass |
| 6 | `--force` does not wait | Switching.test_force_does_not_wait_for_a_reply | Pass |
| 7 | Cancelled while it waits, the old model stays | test_switch.Launchers.test_cancel_while_waiting_for_replies_keeps_the_old_model | Pass |
| 8 | Cancelled while it loads, nothing runs and it prints the command that goes back | Switching.test_cancel_while_the_new_model_loads_leaves_nothing_and_says_how_to_go_back | Pass |
| 9 | A new model that fails to load brings the old one back on the same address | Switching.test_a_model_that_does_not_load_brings_the_old_one_back | Pass |
| 10 | If the old one fails too, nothing runs and the tunnel closes | test_switch.Switching.test_no_history_or_hooks_on_double_failure_and_close_abandoned_tunnel | Pass |
| 11 | Missing or damaged weights are refused before anything stops | WhileServing.test_switch_refuses_files_it_cannot_read | Pass |
| 12 | With nothing serving it starts the model | Switching.test_with_nothing_serving_it_starts_the_model | Pass |
| 13 | A second switch at the same time is refused | test_switch.Switching.test_exclusive_switch_and_stale_source | Pass |
| 14 | The default model is unchanged | test_switch.Switching.test_back_recovers_quant_draft_and_preserves_default | Pass |

### B6. Slots

As a user with two agents, I want two replies at a time, so that one does not wait for the other.

| # | Criterion | Checked by | Result |
|---|---|---|---|
| 1 | The slots open with the next start, and clients are told a smaller window | Slots.test_slots_open_with_the_next_start_and_clients_are_told_less | Pass |
| 2 | A window with no room for two stays at one | Slots.test_a_window_without_room_stays_at_one | Pass |
| 3 | A number that is not valid is refused | test_tools.Slots.test_what_is_not_a_count_changes_nothing | Pass |
| 4 | `slots 1` goes back to one | test_tools.Slots.test_one_takes_the_setting_out | Pass |

### B7. Optimize

As a user whose update went wrong, I want the build that worked, so that I can go on.

| # | Criterion | Checked by | Result |
|---|---|---|---|
| 1 | A window that worked after a retry is listed with the one it came from | by hand, 2026-12-22 and 2026-12-23 | Pass |
| 2 | `--reset` forgets the windows and the build to restore | Builds.test_reset_forgets_the_windows_and_what_restore_needs | Pass |
| 3 | `--restore` brings back the older build that worked and keeps the newer one | Builds.test_restore_brings_back_the_older_build_that_worked | Pass |
| 4 | It refuses while a server is up | WhileServing.test_restore_refuses_while_it_serves | Pass |
| 5 | Both flags at once: exit 2 | by hand, 2026-12-22 and 2026-12-23 | Pass |

### B8. Doctor

As a user whose tool does not answer, I want each part checked, so that I know which one to fix.

| # | Criterion | Checked by | Result |
|---|---|---|---|
| 1 | With a model up it tries a reply and a tool call, and exits 0 | WhileServing.test_doctor_passes_and_tries_a_reply_and_a_tool_call | Pass |
| 2 | A server on another key fails the key check | Checking.test_doctor_names_a_key_the_server_does_not_know | Pass |
| 3 | A model that is loading fails, with the advice to wait | Checking.test_doctor_counts_a_loading_model_as_a_failed_check | Pass |
| 4 | With nothing running: exit 1, and Next is start | Checking.test_doctor_with_the_server_down_fails_and_says_to_start_it | Pass |
| 5 | `--json` holds no key, path or address | WhileServing.test_doctor_json_can_be_shared | Pass |
| 6 | `--no-inference` asks the model nothing | WhileServing.test_doctor_no_inference_asks_the_model_nothing | Pass |
| 7 | An error or an empty reply fails the chat check | test_doctor.Doctor.test_empty_chat_or_http_error_stops_before_tool_request | Pass |

### B9. Share

As a user with a benchmark, I want to give my numbers without giving away my machine, so that others can compare.

| # | Criterion | Checked by | Result |
|---|---|---|---|
| 1 | A report without paths is saved and a link printed | Sharing.test_share_saves_a_report_without_paths_and_prints_a_link | Pass |
| 2 | `--json` prints the report and makes no file | Sharing.test_share_json_prints_the_report_and_makes_no_file | Pass |
| 3 | With no usable benchmark: exit 1, with advice | test_community.Share.test_with_nothing_measured_it_says_how_to_measure | Pass |

### B10. Cursor

As a Cursor user, I want Cursor on my model while it is up and on my own settings when it is not.

| # | Criterion | Checked by | Result |
|---|---|---|---|
| 1, 2, 4 | Connecting gives Cursor the tunnel's address and the served model, a switch changes the model, and `--off` puts every setting back | Clients.test_cursor_follows_the_model_and_gets_its_own_settings_back | Pass |
| 3 | A stop gives my own address back and a start puts kiln's back | test_cursor.Following.test_stop_turns_the_override_off_and_start_back_on | Pass |
| 5 | `--print` changes nothing | test_cursor.Connecting.test_print_changes_nothing | Pass |
| 6 | With Cursor open, the change waits until it closes | test_cursor.WhileCursorIsOpen.test_kiln_cursor_waits_for_you_to_quit_it | Pass |

### B11. OpenCode

As an OpenCode user, I want kiln's model added beside my own providers, so that I lose nothing.

| # | Criterion | Checked by | Result |
|---|---|---|---|
| 1 | The model follows a switch, and `--remove` puts my settings back | Clients.test_opencode_follows_the_model_and_gets_its_own_settings_back | Pass |
| 2 | A config with comments is kept as `.kiln.bak` | test_opencode.WriteTest.test_merges_keeps_the_rest_and_backs_up_once | Pass |
| 3 | A config kiln cannot read is not touched | test_opencode.RefuseTest.test_unparseable_config | Pass |
| 4 | A model I chose after connecting stays when I disconnect (a start or switch does move it to the served model) | test_opencode.DisplacedModelTest.test_a_default_picked_after_connecting_stays | Pass |

### B12. pi

As a pi user, I want the same.

| # | Criterion | Checked by | Result |
|---|---|---|---|
| 1 | The model follows a switch, and `--remove` puts both files back | Clients.test_pi_follows_the_model_and_gets_its_own_settings_back | Pass |
| 2 | With no pi files before, `--remove` leaves the ones kiln made with no provider and no default in them | by hand, 2026-12-22 and 2026-12-23 | Pass |

### B13. The judge

As a user who lets an agent work alone, I want risky tool calls stopped, so that I need not watch each one.

| # | Criterion | Checked by | Result |
|---|---|---|---|
| 1, 2 | Off, it says how to turn it on; enabled beside a served model it runs at once, and its plugin comes and goes with it | JudgeOff.test_enable_starts_it_beside_a_served_model_and_disable_takes_it_away | Pass |
| 3 | `kiln judge` says where it listens and who asks it | Judging.test_status_says_it_is_up_and_who_asks_it | Pass |
| 4 | A safe call is allowed | Judging.test_a_safe_call_runs | Pass |
| 5 | A dangerous call is denied | Judging.test_a_dangerous_call_is_denied | Pass |
| 6 | When the model fails or gives no verdict, the answer is ask | Judging.test_a_call_the_model_cannot_answer_for_is_asked_about | Pass |
| 7 | A web page gets 403 | Judging.test_a_web_page_is_refused | Pass |
| 8 | `disable judge` keeps a Cursor hook of my own, and does not say it removed the file | JudgeOff.test_disable_does_not_say_it_removed_a_hooks_file_it_kept | **Fixed**: the hook stayed, the message said "removed" |
| 9 | The judge gets a slot of its own | Judging.test_the_judge_gets_a_slot_of_its_own | Pass |
| 10 | After a block in Cursor, `kiln approve` lets that call run once | test_judge.CursorHookScript.test_kiln_approve_lets_the_same_call_run_once | Pass |

### B14. Second thoughts

As a user who types things twice or changes their mind, I want no second server and no leftovers.

| # | Criterion | Checked by | Result |
|---|---|---|---|
| 1 | A second start takes over: one server, one tunnel | Starting.test_a_second_start_takes_over_from_the_first | Pass |
| 2 | Of two starts at once, one serves and the other ends with an error | by hand, 2026-12-22 and 2026-12-23 | Pass |
| 3 | Ctrl+C while loading leaves nothing | Starting.test_ctrl_c_while_loading_leaves_nothing_running | Pass |
| 4 | Ctrl+C while serving leaves nothing | test_server.RealStart.test_ctrl_c_closes_a_tunnel_an_earlier_start_opened, test_server.ShutdownHandler.test_ctrl_c_stops_the_server_and_the_tunnel | Pass |
| 5 | Switching to the model already served restarts nothing | WhileServing.test_switching_to_the_model_already_served_restarts_nothing | Pass |
| 6 | A start during a switch wins, with one server and one tunnel | by hand, 2026-12-22 and 2026-12-23 | Pass |

## C. On a real GPU

By hand on 2026-12-22 with v1.4.2: RTX 5090 (32,607 MiB, 1.4 GB of it used
by the desktop), driver 620.85.02, llama.cpp b13145, `qwen4-35b-ablit` at
`Q4_K_M` with the `q8_0` MTP head and projector, no tunnel. The weights were
in the page cache.

"Fixed, seen on the card" means the criterion failed on v1.4.2 on
2026-12-22 and passed on this card on 2026-12-23, and names the test with
stand-ins that guards it.

As the owner of a 32 GB card, I want what kiln plans on paper to hold on the
card, so that a start serves, stays within memory and leaves nothing behind.

| # | Criterion | Measured | Result |
|---|---|---|---|
| 1 | Start and chat with the key | ready in 7.8 s, later about 4 s | Pass |
| 2 | 401 without the key and with a wrong one | on chat, `/v1/models`, `/props`, `/slots` and `/metrics`; `/health` is open | Pass |
| 3 | Board, doctor and `/props` agree while serving | b13145, 212,992 tokens in all three | Pass |
| 3b | And while loading | the board said "running"; doctor blamed other GPU programs. Now "loading", and no blame | Fixed, seen on the card: test_board.Wording.test_a_model_still_loading_is_not_running_yet, test_doctor.Doctor.test_a_loading_model_is_not_other_programs_memory |
| 4 | Vision | both colours and the shape named | Pass |
| 5 | Streaming | 229 chunks, the first after 0.08 s, 365 t/s | Pass |
| 6 | A tool call and its follow-up | right arguments; the reply used the result | Pass |
| 7 | `reasoning_effort` as documented | low, high, xhigh, none: 200; medium, minimal, max: 400 | Pass |
| 8 | A prompt that fills the window works, and a longer one is refused | 207,791 tokens in 28.9 s (7,373 t/s), 0.2 s from cache; 286,867 tokens: 400 | Pass |
| 9 | `slots 4` answers four requests at once, unmixed | 4 of 4 right in 7.6 s; window 196K, clients told 100K | Pass |
| 10 | `--no-mtp` gives a larger window | 364K against 208K; a 372,400-token prompt answered; 200 t/s | Pass; the "no MTP head" message is fixed (A5.4), seen on the card |
| 11 | Stop frees the memory and the port | 0.3 to 0.5 s | Pass |
| 12 | A start with other programs on the card opens a smaller window | 2,560 MiB held: 96K. 5,120 MiB held: 8K, or 96K with `--no-mtp` | Pass; 8K came without advice. Fixed, seen on the card: test_optimize.Launcher.test_adjust_before_first_launch_then_grow_when_free |
| 13 | Running out of memory during the load retries at three quarters, twice at most | 212,992, 159,744, 118,784; ready in 12.6 s | Pass |
| 14 | The larger window returns once the memory is free | stayed at 118,784 with 31.2 GB free. Now back to 212,992 at the next start | Fixed, seen on the card: test_optimize.Launcher.test_a_passing_squeeze_is_not_remembered, test_a_smaller_window_does_not_replace_one_that_worked |
| 15 | With no room at all: a clear error, nothing left | 12,288 MiB held: exit 1 | Pass |
| 16 | `optimize` lists what ran; `--reset` and `KILN_NO_OPTIMIZE` work | most recent first; nothing saved with the variable set | Pass |
| 17 | Ctrl+C, TERM or HUP during the load leaves nothing | gone within 0.2 s, memory back within 0.6 s | Pass |
| 17b | Closing the terminal ends the judge too | the judge stayed on 8081. Now gone within 0.25 s | Fixed, seen on the card: test_server.RealStart.test_a_closed_terminal_shuts_down_as_ctrl_c_does (the stop hooks run) |
| 17c | `kiln stop` during the load | stopped, and called a crash | Pass; the message is fixed, seen on the card: test_server.RealStart.test_a_stop_while_loading_is_not_a_crash |
| 18 | A killed server is noticed | at once by the board and doctor; the start ends after 2.7 s | Pass |
| 19 | A second start replaces the first, and of two at once one wins | one server left each time | Pass |
| 20 | The judge on 14 calls | 14 right, 185 to 568 ms; 0.30 s beside a long reply | Pass |
| 20b | `judge test --limit 40` is a fair quick look | 39 of its 40 cases were safe. Now 19 allow, 16 ask, 5 deny. All 224, in two runs: 95.1% and 94.2% | Fixed, seen on the card: test_judge.Cases.test_a_quick_look_has_dangerous_calls_in_it |
| 21 | Benchmark and share | 41 s. MTP: 268.5 t/s, prefill 9,404. Without: 201.5 and 10,260. Agreement 99.2% | Pass |
| 21b | The benchmark ended by TERM, HUP or a closed terminal leaves no server | 31 tries; the memory is back within about a second | Pass on 2026-12-23: test_bench has the stand-in form |
| 21c | `kiln switch` waits for a long read, and `--wait 0` refuses | 197,821-token prompt: the reply finished, then the switch took about 4 s; refused 6 of 6 | Pass on 2026-12-23 |
| 22 | `kiln tui` while serving | right at 160x48 and 120x40; at 30 rows Run statistics lost its lines, and the Tunnel row promised a tunnel that was off. Now 5 or 6 lines, and "off for the next start" | Fixed, seen on the card: test_tui.App.test_fidelity_lines_give_way_to_the_numbers, test_tui.App.test_a_start_without_the_tunnel_is_not_said_to_open_one |

Planned against measured memory, in MiB, for this server alone. Every
planned window fitted when it was filled; the most the whole card held was
30,334 of 32,607 MiB.

| Setup | Window | Planned | After load | Peak |
|---|---|---|---|---|
| MTP, 1 slot | 208K | 30,190 | 28,304 | 28,535 |
| MTP, 4 slots | 196K | 30,217 | 28,660 | 28,931 (window not filled) |
| No MTP | 364K | 29,908 | 28,442 | 28,650 |

Not covered: a cold load from disk, a real tunnel, the real Cursor, OpenCode
and pi, `kiln switch` between two real models, Muse Glimmer, `optimize
--restore`, and WSL, Windows or macOS on a real GPU.
