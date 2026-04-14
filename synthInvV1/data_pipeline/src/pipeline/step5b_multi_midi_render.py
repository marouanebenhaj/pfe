"""
step5b_multi_midi_render.py — V3 multi-MIDI rendering

Renders each existing preset at 3 FIXED MIDI notes per timbre instead of
1 random note (as done by step5). This triples the dataset size from ~42k
to ~127k samples and gives the FiLM pitch conditioning module proper training
signal ("same parameters, different pitch -> different audio").

Reuses the same audio directory and combined_dataset.jsonl as step5.
The checkpoint system (hash = sorted_params + midi_note) automatically
skips any (preset, note) combination already rendered by step5.

Run from pfe/data_pipeline/:
    ..\venv\Scripts\python.exe -m src.pipeline.step5b_multi_midi_render
"""

import json
import hashlib
import traceback
import os

from pedalboard import load_plugin
from mido import Message
import soundfile as sf

from config.vital_config import VITAL_PRESET_FILE_PATH, VITAL_VST3_PLUGIN_PATH, MIDI_INFO
from config.file_paths import AUDIO_DIR, DATASET_DIR, PRESETS_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)

sample_rate      = MIDI_INFO["SAMPLE_RATE"]
duration_seconds = MIDI_INFO["DURATION_SECONDS"]
velocity         = MIDI_INFO["VELOCITY"]
buffer_size      = MIDI_INFO["BUFFER_SIZE"]

# Fixed MIDI triplets per timbre — chosen to span the timbre's natural range
# evenly so pitch conditioning sees low/mid/high within each timbre.
TIMBRE_MIDI_NOTES = {
    "bass":   [24, 36, 48],   # C1, C2, C3  — sub/mid/upper bass
    "lead":   [48, 60, 72],   # C3, C4, C5  — low/mid/high lead
    "pad":    [36, 54, 72],   # C2, Gb3, C5 — spread across pad range
    "percs":  [36, 60, 78],   # C2, C4, F#5 — kick/snare-mid/hat territory
    "random": [24, 48, 72],   # C1, C3, C5  — three octaves across full range
}

TIMBRE_JSONL = {
    "bass":   "bass_presets.jsonl",
    "lead":   "lead_presets.jsonl",
    "pad":    "pad_presets.jsonl",
    "percs":  "percs_presets.jsonl",
    "random": "random_presets.jsonl",
}


def _load_existing_hashes(combined_dataset_file: str) -> set:
    """Return the set of preset_id hashes already present in the dataset."""
    hashes = set()
    if not os.path.exists(combined_dataset_file):
        logger.warning(f"Dataset file not found: {combined_dataset_file}. Starting fresh.")
        return hashes

    logger.info(f"Scanning existing dataset for already-rendered hashes: {combined_dataset_file}")
    with open(combined_dataset_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                pid = data.get("preset_id")
                if pid:
                    hashes.add(pid)
            except json.JSONDecodeError:
                pass

    logger.info(f"Found {len(hashes)} already-rendered hashes to skip.")
    return hashes


def _render_timbre(timbre_name: str, midi_notes: list, preset_jsonl: str,
                   out_file, existing_hashes: set) -> tuple:
    """
    Render all presets in `preset_jsonl` at each of the given `midi_notes`.
    Returns (rendered_count, skipped_count).
    """
    rendered = 0
    skipped  = 0

    # Load plugin once per timbre (cheaper than per-note)
    plugin = None
    try:
        plugin = load_plugin(VITAL_VST3_PLUGIN_PATH)
        plugin.load_preset(VITAL_PRESET_FILE_PATH)
        logger.info(f"[{timbre_name}] Vital plugin loaded.")
    except Exception as e:
        logger.error(f"[{timbre_name}] Failed to load Vital: {e}")
        return rendered, skipped

    try:
        with open(preset_jsonl, "r", encoding="utf-8") as pf:
            lines = pf.readlines()

        logger.info(f"[{timbre_name}] {len(lines)} presets x {len(midi_notes)} notes = "
                    f"{len(lines) * len(midi_notes)} candidate renders.")

        for line_num, line in enumerate(lines, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                preset_params = json.loads(line)
            except json.JSONDecodeError as e:
                logger.error(f"[{timbre_name}] JSON error on line {line_num}: {e}")
                continue

            for midi_note in midi_notes:
                # Compute hash: same formula as step5 so duplicates are detected
                hash_input = json.dumps(preset_params, sort_keys=True) + str(midi_note)
                params_hash = hashlib.md5(hash_input.encode("utf-8")).hexdigest()[:8]

                if params_hash in existing_hashes:
                    skipped += 1
                    continue

                # --- Render ---
                try:
                    plugin.load_preset(VITAL_PRESET_FILE_PATH)

                    for param_name, param_value in preset_params.items():
                        try:
                            if param_name == "oscillator_2_transpose" and isinstance(param_value, str):
                                try:
                                    param_value = float(param_value)
                                except ValueError:
                                    logger.error(f"[{timbre_name}] Cannot convert "
                                                 f"oscillator_2_transpose '{param_value}'. Skipping param.")
                                    continue
                            setattr(plugin, param_name, param_value)
                        except AttributeError:
                            logger.warning(f"[{timbre_name}] Unknown param '{param_name}'.")
                        except Exception as set_e:
                            logger.error(f"[{timbre_name}] Error setting '{param_name}'={param_value}: {set_e}")

                    midi_messages = [
                        Message("note_on",  note=midi_note, velocity=velocity, time=0),
                        Message("note_off", note=midi_note, velocity=0,        time=duration_seconds),
                    ]

                    audio = plugin(
                        midi_messages=midi_messages,
                        duration=duration_seconds,
                        sample_rate=sample_rate,
                        num_channels=2,
                        buffer_size=buffer_size,
                    )

                    audio_path = AUDIO_DIR / f"{timbre_name}_note{midi_note}_{params_hash}.wav"
                    sf.write(audio_path, audio.T, sample_rate)

                    entry = preset_params.copy()
                    entry["timbre_name"]     = timbre_name
                    entry["preset_id"]       = params_hash
                    entry["midi_note"]       = midi_note
                    entry["audio_file_path"] = str(audio_path)

                    json.dump(entry, out_file)
                    out_file.write("\n")
                    out_file.flush()

                    # Mark as done so later notes of same preset aren't double-counted
                    existing_hashes.add(params_hash)
                    rendered += 1

                    if (rendered + skipped) % 500 == 0:
                        logger.info(f"[{timbre_name}] Progress: {rendered} rendered, "
                                    f"{skipped} skipped (total processed: {rendered + skipped})")

                except Exception as render_e:
                    logger.error(f"[{timbre_name}] Render error preset {line_num} note {midi_note}: {render_e}")
                    traceback.print_exc()

    except FileNotFoundError:
        logger.error(f"[{timbre_name}] Presets file not found: {preset_jsonl}")
    except Exception as e:
        logger.error(f"[{timbre_name}] Unexpected error: {e}")
        traceback.print_exc()
    finally:
        if plugin:
            del plugin
            logger.info(f"[{timbre_name}] Plugin unloaded.")

    logger.info(f"[{timbre_name}] Done: {rendered} rendered, {skipped} skipped.")
    return rendered, skipped


def run_step5b():
    os.makedirs(AUDIO_DIR,   exist_ok=True)
    os.makedirs(DATASET_DIR, exist_ok=True)

    combined_file = os.path.join(DATASET_DIR, "combined_dataset.jsonl")
    existing_hashes = _load_existing_hashes(combined_file)

    total_rendered = 0
    total_skipped  = 0

    with open(combined_file, "a", encoding="utf-8") as out_f:
        for timbre_name, midi_notes in TIMBRE_MIDI_NOTES.items():
            logger.info(f"\n=== step5b: {timbre_name.upper()} @ notes {midi_notes} ===")
            preset_jsonl = PRESETS_DIR / TIMBRE_JSONL[timbre_name]

            rendered, skipped = _render_timbre(
                timbre_name=timbre_name,
                midi_notes=midi_notes,
                preset_jsonl=preset_jsonl,
                out_file=out_f,
                existing_hashes=existing_hashes,
            )
            total_rendered += rendered
            total_skipped  += skipped
            logger.info(f"=== {timbre_name.upper()} complete: {rendered} new, {skipped} skipped ===\n")

    logger.info(
        f"step5b finished. Total new renders: {total_rendered}, "
        f"total skipped (already existed): {total_skipped}."
    )
    logger.info(f"Combined dataset: {combined_file}")
    return True


if __name__ == "__main__":
    if run_step5b():
        logger.info("step5b completed successfully.")
    else:
        logger.error("step5b failed.")
