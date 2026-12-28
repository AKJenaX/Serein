"""Deterministic semantic taxonomy covering all 521 AudioSet / YAMNet labels.

Scientific notice:
- Mapping a model label to a semantic category organizes detection evidence for
  human understanding and filtering. It does NOT prove physical source identity
  or establish that multiple labels in the same category came from one emitter.
- Every original YAMNet class index and display name is preserved verbatim.
- Unknown future labels deterministically fall back to `other_environmental`.
"""

from dataclasses import dataclass
from typing import Literal

TAXONOMY_VERSION = "1.0.0"
TAXONOMY_SOURCE = "google/yamnet-audioset-521"

TaxonomyCategory = Literal[
    "transportation",
    "mechanical",
    "human_activity",
    "nature",
    "weather",
    "animals",
    "domestic",
    "construction",
    "music",
    "alerts_signals",
    "ambience_noise",
    "other_environmental",
]

VALID_CATEGORIES: tuple[TaxonomyCategory, ...] = (
    "transportation",
    "mechanical",
    "human_activity",
    "nature",
    "weather",
    "animals",
    "domestic",
    "construction",
    "music",
    "alerts_signals",
    "ambience_noise",
    "other_environmental",
)

CATEGORY_DISPLAY_NAMES: dict[TaxonomyCategory, str] = {
    "transportation": "Transportation",
    "mechanical": "Mechanical",
    "human_activity": "Human Activity",
    "nature": "Nature",
    "weather": "Weather",
    "animals": "Animals",
    "domestic": "Domestic",
    "construction": "Construction",
    "music": "Music",
    "alerts_signals": "Alerts & Signals",
    "ambience_noise": "Ambience & Noise",
    "other_environmental": "Other Environmental",
}

MappingProvenance = Literal["explicit_audioset_521", "unknown_fallback"]


@dataclass(frozen=True, slots=True)
class TaxonomyEntry:
    class_index: int
    class_name: str
    category: TaxonomyCategory
    taxonomy_version: str = TAXONOMY_VERSION
    provenance: MappingProvenance = "explicit_audioset_521"


# Explicit contiguous AudioSet index ranges verified against backend/models/yamnet/yamnet_class_map.csv.
_EXPLICIT_RANGES: tuple[tuple[int, int, TaxonomyCategory], ...] = (
    (0, 66, "human_activity"),
    (67, 131, "animals"),
    (132, 276, "music"),
    (277, 281, "weather"),
    (282, 293, "nature"),
    (294, 336, "transportation"),
    (337, 347, "mechanical"),
    (348, 381, "domestic"),
    (382, 397, "alerts_signals"),
    (398, 411, "mechanical"),
    (412, 419, "construction"),
    (420, 430, "other_environmental"),
    (431, 493, "other_environmental"),
    (494, 520, "ambience_noise"),
)

# Surgical per-index overrides verified verbatim from yamnet_class_map.csv.
_EXPLICIT_OVERRIDES: dict[int, TaxonomyCategory] = {
    # Animals range override: Cowbell is a percussion instrument
    87: "music",
    # Music range overrides
    198: "transportation",  # Bicycle bell
    201: "domestic",  # Wind chime
    # Weather range overrides
    278: "nature",  # Rustling leaves
    279: "ambience_noise",  # Wind noise (microphone)
    # Nature range overrides
    283: "weather",  # Rain
    284: "weather",  # Raindrop
    285: "weather",  # Rain on surface
    290: "mechanical",  # Steam
    # Transportation range overrides: sirens & alarms
    304: "alerts_signals",  # Car alarm
    313: "alerts_signals",  # Reversing beeps
    317: "alerts_signals",  # Police car (siren)
    318: "alerts_signals",  # Ambulance (siren)
    319: "alerts_signals",  # Fire engine, fire truck (siren)
    # Mechanical range override
    341: "construction",  # Chainsaw
    # Domestic range overrides
    349: "alerts_signals",  # Doorbell
    350: "alerts_signals",  # Ding-dong
    # Physical / acoustic event descriptors (431..493)
    438: "nature",  # Liquid
    439: "nature",  # Splash, splatter
    440: "nature",  # Slosh
    441: "nature",  # Squish
    442: "domestic",  # Drip
    443: "domestic",  # Pour
    444: "nature",  # Trickle, dribble
    445: "nature",  # Gush
    446: "domestic",  # Fill (with liquid)
    447: "domestic",  # Spray
    448: "mechanical",  # Pump (liquid)
    449: "domestic",  # Stir
    450: "domestic",  # Boiling
    451: "alerts_signals",  # Sonar
    475: "alerts_signals",  # Beep, bleep
    476: "alerts_signals",  # Ping
    477: "alerts_signals",  # Ding
    479: "mechanical",  # Squeal
    480: "mechanical",  # Creak
    481: "nature",  # Rustle
    482: "mechanical",  # Whir
    483: "mechanical",  # Clatter
    484: "domestic",  # Sizzle
    485: "mechanical",  # Clicking
    486: "mechanical",  # Clickety-clack
    487: "mechanical",  # Rumble
    488: "nature",  # Plop
    490: "mechanical",  # Hum
    # Ambience / noise range overrides (494..520)
    495: "other_environmental",  # Sine wave
    496: "other_environmental",  # Harmonic
    497: "other_environmental",  # Chirp tone
    498: "other_environmental",  # Sound effect
    499: "other_environmental",  # Pulse
    510: "mechanical",  # Mains hum
    516: "mechanical",  # Throbbing
    517: "mechanical",  # Vibration
    518: "domestic",  # Television
    519: "domestic",  # Radio
}

# Exact 521-entry table built from official yamnet_class_map.csv display names.
_AUDIOSET_521_NAMES: tuple[str, ...] = (
    "Speech", "Child speech, kid speaking", "Conversation", "Narration, monologue",
    "Babbling", "Speech synthesizer", "Shout", "Bellow", "Whoop", "Yell",
    "Children shouting", "Screaming", "Whispering", "Laughter", "Baby laughter",
    "Giggle", "Snicker", "Belly laugh", "Chuckle, chortle", "Crying, sobbing",
    "Baby cry, infant cry", "Whimper", "Wail, moan", "Sigh", "Singing", "Choir",
    "Yodeling", "Chant", "Mantra", "Child singing", "Synthetic singing", "Rapping",
    "Humming", "Groan", "Grunt", "Whistling", "Breathing", "Wheeze", "Snoring",
    "Gasp", "Pant", "Snort", "Cough", "Throat clearing", "Sneeze", "Sniff", "Run",
    "Shuffle", "Walk, footsteps", "Chewing, mastication", "Biting", "Gargling",
    "Stomach rumble", "Burping, eructation", "Hiccup", "Fart", "Hands",
    "Finger snapping", "Clapping", "Heart sounds, heartbeat", "Heart murmur",
    "Cheering", "Applause", "Chatter", "Crowd", "Hubbub, speech noise, speech babble",
    "Children playing", "Animal", "Domestic animals, pets", "Dog", "Bark", "Yip",
    "Howl", "Bow-wow", "Growling", "Whimper (dog)", "Cat", "Purr", "Meow", "Hiss",
    "Caterwaul", "Livestock, farm animals, working animals", "Horse", "Clip-clop",
    "Neigh, whinny", "Cattle, bovinae", "Moo", "Cowbell", "Pig", "Oink", "Goat",
    "Bleat", "Sheep", "Fowl", "Chicken, rooster", "Cluck",
    "Crowing, cock-a-doodle-doo", "Turkey", "Gobble", "Duck", "Quack", "Goose",
    "Honk", "Wild animals", "Roaring cats (lions, tigers)", "Roar", "Bird",
    "Bird vocalization, bird call, bird song", "Chirp, tweet", "Squawk",
    "Pigeon, dove", "Coo", "Crow", "Caw", "Owl", "Hoot",
    "Bird flight, flapping wings", "Canidae, dogs, wolves", "Rodents, rats, mice",
    "Mouse", "Patter", "Insect", "Cricket", "Mosquito", "Fly, housefly", "Buzz",
    "Bee, wasp, etc.", "Frog", "Croak", "Snake", "Rattle", "Whale vocalization",
    "Music", "Musical instrument", "Plucked string instrument", "Guitar",
    "Electric guitar", "Bass guitar", "Acoustic guitar",
    "Steel guitar, slide guitar", "Tapping (guitar technique)", "Strum", "Banjo",
    "Sitar", "Mandolin", "Zither", "Ukulele", "Keyboard (musical)", "Piano",
    "Electric piano", "Organ", "Electronic organ", "Hammond organ", "Synthesizer",
    "Sampler", "Harpsichord", "Percussion", "Drum kit", "Drum machine", "Drum",
    "Snare drum", "Rimshot", "Drum roll", "Bass drum", "Timpani", "Tabla", "Cymbal",
    "Hi-hat", "Wood block", "Tambourine", "Rattle (instrument)", "Maraca", "Gong",
    "Tubular bells", "Mallet percussion", "Marimba, xylophone", "Glockenspiel",
    "Vibraphone", "Steelpan", "Orchestra", "Brass instrument", "French horn",
    "Trumpet", "Trombone", "Bowed string instrument", "String section",
    "Violin, fiddle", "Pizzicato", "Cello", "Double bass",
    "Wind instrument, woodwind instrument", "Flute", "Saxophone", "Clarinet", "Harp",
    "Bell", "Church bell", "Jingle bell", "Bicycle bell", "Tuning fork", "Chime",
    "Wind chime", "Change ringing (campanology)", "Harmonica", "Accordion",
    "Bagpipes", "Didgeridoo", "Shofar", "Theremin", "Singing bowl",
    "Scratching (performance technique)", "Pop music", "Hip hop music", "Beatboxing",
    "Rock music", "Heavy metal", "Punk rock", "Grunge", "Progressive rock",
    "Rock and roll", "Psychedelic rock", "Rhythm and blues", "Soul music", "Reggae",
    "Country", "Swing music", "Bluegrass", "Funk", "Folk music",
    "Middle Eastern music", "Jazz", "Disco", "Classical music", "Opera",
    "Electronic music", "House music", "Techno", "Dubstep", "Drum and bass",
    "Electronica", "Electronic dance music", "Ambient music", "Trance music",
    "Music of Latin America", "Salsa music", "Flamenco", "Blues",
    "Music for children", "New-age music", "Vocal music", "A capella",
    "Music of Africa", "Afrobeat", "Christian music", "Gospel music",
    "Music of Asia", "Carnatic music", "Music of Bollywood", "Ska",
    "Traditional music", "Independent music", "Song", "Background music",
    "Theme music", "Jingle (music)", "Soundtrack music", "Lullaby",
    "Video game music", "Christmas music", "Dance music", "Wedding music",
    "Happy music", "Sad music", "Tender music", "Exciting music", "Angry music",
    "Scary music", "Wind", "Rustling leaves", "Wind noise (microphone)",
    "Thunderstorm", "Thunder", "Water", "Rain", "Raindrop", "Rain on surface",
    "Stream", "Waterfall", "Ocean", "Waves, surf", "Steam", "Gurgling", "Fire",
    "Crackle", "Vehicle", "Boat, Water vehicle", "Sailboat, sailing ship",
    "Rowboat, canoe, kayak", "Motorboat, speedboat", "Ship", "Motor vehicle (road)",
    "Car", "Vehicle horn, car horn, honking", "Toot", "Car alarm",
    "Power windows, electric windows", "Skidding", "Tire squeal", "Car passing by",
    "Race car, auto racing", "Truck", "Air brake", "Air horn, truck horn",
    "Reversing beeps", "Ice cream truck, ice cream van", "Bus", "Emergency vehicle",
    "Police car (siren)", "Ambulance (siren)", "Fire engine, fire truck (siren)",
    "Motorcycle", "Traffic noise, roadway noise", "Rail transport", "Train",
    "Train whistle", "Train horn", "Railroad car, train wagon",
    "Train wheels squealing", "Subway, metro, underground", "Aircraft",
    "Aircraft engine", "Jet engine", "Propeller, airscrew", "Helicopter",
    "Fixed-wing aircraft, airplane", "Bicycle", "Skateboard", "Engine",
    "Light engine (high frequency)", "Dental drill, dentist's drill", "Lawn mower",
    "Chainsaw", "Medium engine (mid frequency)", "Heavy engine (low frequency)",
    "Engine knocking", "Engine starting", "Idling", "Accelerating, revving, vroom",
    "Door", "Doorbell", "Ding-dong", "Sliding door", "Slam", "Knock", "Tap",
    "Squeak", "Cupboard open or close", "Drawer open or close",
    "Dishes, pots, and pans", "Cutlery, silverware", "Chopping (food)",
    "Frying (food)", "Microwave oven", "Blender", "Water tap, faucet",
    "Sink (filling or washing)", "Bathtub (filling or washing)", "Hair dryer",
    "Toilet flush", "Toothbrush", "Electric toothbrush", "Vacuum cleaner",
    "Zipper (clothing)", "Keys jangling", "Coin (dropping)", "Scissors",
    "Electric shaver, electric razor", "Shuffling cards", "Typing", "Typewriter",
    "Computer keyboard", "Writing", "Alarm", "Telephone", "Telephone bell ringing",
    "Ringtone", "Telephone dialing, DTMF", "Dial tone", "Busy signal",
    "Alarm clock", "Siren", "Civil defense siren", "Buzzer",
    "Smoke detector, smoke alarm", "Fire alarm", "Foghorn", "Whistle",
    "Steam whistle", "Mechanisms", "Ratchet, pawl", "Clock", "Tick", "Tick-tock",
    "Gears", "Pulleys", "Sewing machine", "Mechanical fan", "Air conditioning",
    "Cash register", "Printer", "Camera", "Single-lens reflex camera", "Tools",
    "Hammer", "Jackhammer", "Sawing", "Filing (rasp)", "Sanding", "Power tool",
    "Drill", "Explosion", "Gunshot, gunfire", "Machine gun", "Fusillade",
    "Artillery fire", "Cap gun", "Fireworks", "Firecracker", "Burst, pop",
    "Eruption", "Boom", "Wood", "Chop", "Splinter", "Crack", "Glass",
    "Chink, clink", "Shatter", "Liquid", "Splash, splatter", "Slosh", "Squish",
    "Drip", "Pour", "Trickle, dribble", "Gush", "Fill (with liquid)", "Spray",
    "Pump (liquid)", "Stir", "Boiling", "Sonar", "Arrow", "Whoosh, swoosh, swish",
    "Thump, thud", "Thunk", "Electronic tuner", "Effects unit", "Chorus effect",
    "Basketball bounce", "Bang", "Slap, smack", "Whack, thwack", "Smash, crash",
    "Breaking", "Bouncing", "Whip", "Flap", "Scratch", "Scrape", "Rub", "Roll",
    "Crushing", "Crumpling, crinkling", "Tearing", "Beep, bleep", "Ping", "Ding",
    "Clang", "Squeal", "Creak", "Rustle", "Whir", "Clatter", "Sizzle", "Clicking",
    "Clickety-clack", "Rumble", "Plop", "Jingle, tinkle", "Hum", "Zing", "Boing",
    "Crunch", "Silence", "Sine wave", "Harmonic", "Chirp tone", "Sound effect",
    "Pulse", "Inside, small room", "Inside, large room or hall",
    "Inside, public space", "Outside, urban or manmade",
    "Outside, rural or natural", "Reverberation", "Echo", "Noise",
    "Environmental noise", "Static", "Mains hum", "Distortion", "Sidetone",
    "Cacophony", "White noise", "Pink noise", "Throbbing", "Vibration",
    "Television", "Radio", "Field recording",
)


def _category_for_index(idx: int) -> TaxonomyCategory:
    if idx in _EXPLICIT_OVERRIDES:
        return _EXPLICIT_OVERRIDES[idx]
    for lo, hi, cat in _EXPLICIT_RANGES:
        if lo <= idx <= hi:
            return cat
    return "other_environmental"


def _build_taxonomy() -> tuple[dict[int, TaxonomyEntry], dict[str, TaxonomyEntry]]:
    if len(_AUDIOSET_521_NAMES) != 521:
        raise RuntimeError(f"Expected 521 AudioSet names, got {len(_AUDIOSET_521_NAMES)}.")
    by_index: dict[int, TaxonomyEntry] = {}
    by_name: dict[str, TaxonomyEntry] = {}
    for idx, name in enumerate(_AUDIOSET_521_NAMES):
        cat = _category_for_index(idx)
        entry = TaxonomyEntry(class_index=idx, class_name=name, category=cat)
        by_index[idx] = entry
        # Preserve deterministic first-entry lookup if duplicate display names ever existed.
        if name not in by_name:
            by_name[name] = entry
    return by_index, by_name


TAXONOMY_BY_INDEX, TAXONOMY_BY_NAME = _build_taxonomy()


def map_label_to_taxonomy(class_index: int | None, class_name: str) -> TaxonomyEntry:
    """Deterministically map a model label to a semantic TaxonomyEntry.

    Resolution precedence (strict, case-sensitive for canonical AudioSet names):
    1. Valid `class_index` (`0..520`):
       - Empty `class_name` (index-only lookup) or exact match against the canonical
         indexed name returns the explicit AudioSet entry.
       - Non-empty conflicting `class_name` (including case mismatch) returns
         `unknown_fallback` preserving the supplied index and name — NEVER silently
         remaps to another class by name.
    2. `class_index is None` (name-only lookup):
       - Exact match against a canonical AudioSet name returns that entry.
    3. Unknown/negative/out-of-range index or unknown name:
       - Deterministically returns `other_environmental` with `provenance="unknown_fallback"`.
    """
    clean_name = class_name.strip()
    if class_index is not None:
        if class_index in TAXONOMY_BY_INDEX:
            entry = TAXONOMY_BY_INDEX[class_index]
            if not clean_name or entry.class_name == clean_name:
                return entry
            return TaxonomyEntry(
                class_index=class_index,
                class_name=clean_name,
                category="other_environmental",
                taxonomy_version=TAXONOMY_VERSION,
                provenance="unknown_fallback",
            )
        fallback_idx = class_index if class_index >= 0 else -1
        return TaxonomyEntry(
            class_index=fallback_idx,
            class_name=clean_name or "Unknown",
            category="other_environmental",
            taxonomy_version=TAXONOMY_VERSION,
            provenance="unknown_fallback",
        )

    if clean_name in TAXONOMY_BY_NAME:
        return TAXONOMY_BY_NAME[clean_name]
    return TaxonomyEntry(
        class_index=-1,
        class_name=clean_name or "Unknown",
        category="other_environmental",
        taxonomy_version=TAXONOMY_VERSION,
        provenance="unknown_fallback",
    )


def get_taxonomy_snapshot() -> list[TaxonomyEntry]:
    """Return all 521 explicit AudioSet mappings ordered by class index."""
    return [TAXONOMY_BY_INDEX[i] for i in range(521)]
