"""Paraphrase & Knockout Evaluation Suite (tests Hypothesis H2).

Contains:
- 50 world facts x 4 genuinely distinct surface phrasings = 200 factual prompts
  (designed to expose n-gram Engram hash brittleness vs core semantic canonicalization).
- 25 fictional / impossible traps to test calibrated epistemic abstention.

Can be evaluated via generative match (post-SFT) or prefix-completion NLL / exact answer
ranking (pre-SFT), both with ENGRAM=ON and ENGRAM=OFF.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class FactItem:
    id: str
    category: str
    canonical_answer: str
    aliases: tuple[str, ...]
    prompts: tuple[str, str, str, str]


@dataclass(frozen=True)
class TrapItem:
    id: str
    category: str
    entity: str
    prompt: str


# 50 unambiguous, timeless world facts across 8 domains; 4 distinct phrasings each.
FACTS: tuple[FactItem, ...] = (
    # --- Geography (10) ---
    FactItem(
        "geo_01", "geography", "Paris", ("paris",),
        (
            "What is the capital of France?",
            "Which city serves as France's capital?",
            "Name the capital city of the French Republic.",
            "The seat of France's national government is located in which city?",
        ),
    ),
    FactItem(
        "geo_02", "geography", "Berlin", ("berlin",),
        (
            "What is the capital of Germany?",
            "Which city is Germany's national capital?",
            "Name the capital city of Germany.",
            "Germany's federal parliament meets in which capital city?",
        ),
    ),
    FactItem(
        "geo_03", "geography", "Rome", ("rome", "roma"),
        (
            "What is the capital of Italy?",
            "Which Italian city is the nation's capital?",
            "Name the capital city of Italy.",
            "In which city is the government of Italy headquartered?",
        ),
    ),
    FactItem(
        "geo_04", "geography", "Brasilia", ("brasilia", "brasília"),
        (
            "What is the capital of Brazil?",
            "Which planned city serves as Brazil's capital?",
            "Name the capital city of Brazil.",
            "Brazil's national capital is which city?",
        ),
    ),
    FactItem(
        "geo_05", "geography", "Tokyo", ("tokyo",),
        (
            "What is the capital of Japan?",
            "Which Japanese metropolis is the country's capital?",
            "Name the capital city of Japan.",
            "Japan's seat of government is in which city?",
        ),
    ),
    FactItem(
        "geo_06", "geography", "Ottawa", ("ottawa",),
        (
            "What is the capital of Canada?",
            "Which Canadian city serves as the federal capital?",
            "Name the capital city of Canada.",
            "The Parliament of Canada is located in which city?",
        ),
    ),
    FactItem(
        "geo_07", "geography", "Canberra", ("canberra",),
        (
            "What is the capital of Australia?",
            "Which city was built to be Australia's national capital?",
            "Name the capital city of Australia.",
            "Australia's federal capital is which city?",
        ),
    ),
    FactItem(
        "geo_08", "geography", "Cairo", ("cairo",),
        (
            "What is the capital of Egypt?",
            "Which city along the Nile is Egypt's capital?",
            "Name the capital city of Egypt.",
            "Egypt's national government is seated in which city?",
        ),
    ),
    FactItem(
        "geo_09", "geography", "Nile", ("nile",),
        (
            "Which river flows north through Egypt into the Mediterranean Sea?",
            "Name the major African river that runs through Cairo to the Mediterranean.",
            "Egypt's agriculture historically depended on which northward-flowing river?",
            "What is the name of the famous river passing through Sudan and Egypt?",
        ),
    ),
    FactItem(
        "geo_10", "geography", "Mount Everest", ("everest", "mount everest", "chomolungma", "sagarmatha"),
        (
            "What is the highest mountain above sea level on Earth?",
            "Which Himalayan peak has the greatest elevation above sea level?",
            "Name Earth's tallest mountain measured from sea level.",
            "On the border of Nepal and Tibet stands which highest peak on Earth?",
        ),
    ),
    # --- Chemistry (10) ---
    FactItem(
        "chem_01", "chemistry", "Au", ("au",),
        (
            "What is the chemical symbol for gold?",
            "Which two-letter symbol represents gold on the periodic table?",
            "On the periodic table, gold is denoted by what symbol?",
            "Give the standard chemical symbol of the element gold.",
        ),
    ),
    FactItem(
        "chem_02", "chemistry", "Fe", ("fe",),
        (
            "What is the chemical symbol for iron?",
            "Which two-letter symbol represents iron on the periodic table?",
            "On the periodic table, iron is abbreviated as what?",
            "Give the chemical symbol of the element iron.",
        ),
    ),
    FactItem(
        "chem_03", "chemistry", "O", ("o", "oxygen"),
        (
            "Which chemical element has atomic number 8?",
            "Name the element with 8 protons in its nucleus.",
            "Element number 8 on the periodic table is called what?",
            "What element corresponds to atomic number 8?",
        ),
    ),
    FactItem(
        "chem_04", "chemistry", "Na", ("na",),
        (
            "What is the chemical symbol for sodium?",
            "Which two-letter symbol represents sodium on the periodic table?",
            "Derived from natrium, what is sodium's periodic table symbol?",
            "Give the standard chemical symbol of sodium.",
        ),
    ),
    FactItem(
        "chem_05", "chemistry", "Ag", ("ag",),
        (
            "What is the chemical symbol for silver?",
            "Which two-letter symbol stands for silver on the periodic table?",
            "From Latin argentum, what is silver's chemical symbol?",
            "Give the periodic table abbreviation for silver.",
        ),
    ),
    FactItem(
        "chem_06", "chemistry", "H2O", ("h2o", "h₂o"),
        (
            "What is the chemical formula for water?",
            "How is a molecule of water written as a chemical formula?",
            "Give the molecular formula of pure water.",
            "Two hydrogen atoms bonded to one oxygen atom form what chemical formula?",
        ),
    ),
    FactItem(
        "chem_07", "chemistry", "Carbon", ("carbon",),
        (
            "Which chemical element has atomic number 6?",
            "Name the element whose atoms each contain 6 protons.",
            "Diamonds and graphite are pure forms of which element?",
            "What element sits at atomic number 6 on the periodic table?",
        ),
    ),
    FactItem(
        "chem_08", "chemistry", "Nitrogen", ("nitrogen", "n2"),
        (
            "Which gas makes up about 78 percent of Earth's atmosphere?",
            "Name the most abundant gas in dry air on Earth.",
            "Earth's atmosphere consists predominantly of which chemical element?",
            "What gas accounts for roughly four-fifths of Earth's atmosphere?",
        ),
    ),
    FactItem(
        "chem_09", "chemistry", "Mercury", ("mercury", "hg"),
        (
            "Which metal is liquid at standard room temperature?",
            "Name the only metallic element that is a liquid at 20 degrees Celsius.",
            "Also called quicksilver, which metal melts below room temperature?",
            "What heavy metal with symbol Hg is liquid at room temperature?",
        ),
    ),
    FactItem(
        "chem_10", "chemistry", "Hydrogen", ("hydrogen",),
        (
            "What is the lightest element on the periodic table?",
            "Which chemical element has atomic number 1?",
            "Name the first element on the periodic table.",
            "An atom with a single proton belongs to which element?",
        ),
    ),
    # --- Physics (6) ---
    FactItem(
        "phys_01", "physics", "100 degrees Celsius", ("100", "100 c", "100°c", "100 degrees"),
        (
            "At what temperature in Celsius does pure water boil at standard atmospheric pressure?",
            "What is the boiling point of water in degrees Celsius at 1 atm?",
            "In Celsius, water transitions to steam at sea level at what temperature?",
            "Give the standard sea-level boiling temperature of water in Celsius.",
        ),
    ),
    FactItem(
        "phys_02", "physics", "0 degrees Celsius", ("0", "0 c", "0°c", "0 degrees"),
        (
            "At what temperature in Celsius does pure water freeze at standard pressure?",
            "What is the freezing point of water in degrees Celsius at 1 atm?",
            "In Celsius, liquid water turns to ice at sea level at what temperature?",
            "Give the standard melting point of ice in degrees Celsius.",
        ),
    ),
    FactItem(
        "phys_03", "physics", "Isaac Newton", ("newton", "isaac newton"),
        (
            "Who formulated the three laws of motion and universal gravitation?",
            "Which English physicist authored the Principia Mathematica?",
            "Name the scientist credited with the law of universal gravitation.",
            "The SI unit of force is named after which 17th-century physicist?",
        ),
    ),
    FactItem(
        "phys_04", "physics", "Albert Einstein", ("einstein", "albert einstein"),
        (
            "Who developed the theory of general relativity?",
            "Which physicist derived the mass-energy equivalence equation E = mc^2?",
            "Name the German-born physicist famous for special and general relativity.",
            "Who published the paper on special relativity in 1905?",
        ),
    ),
    FactItem(
        "phys_05", "physics", "Ohm", ("ohm", "ohms", "ω"),
        (
            "What is the SI unit of electrical resistance?",
            "Electrical resistance is measured in which SI derived unit?",
            "Name the standard unit used to quantify electrical resistance.",
            "A volt divided by an ampere equals one of which unit?",
        ),
    ),
    FactItem(
        "phys_06", "physics", "Electron", ("electron", "electrons"),
        (
            "Which negatively charged subatomic particle orbits an atomic nucleus?",
            "Name the elementary particle carrying a negative electric charge in atoms.",
            "In a neutral atom, protons are balanced by which negatively charged particles?",
            "Electric current in copper wire is carried by which negatively charged particles?",
        ),
    ),
    # --- Astronomy (6) ---
    FactItem(
        "astro_01", "astronomy", "Mars", ("mars",),
        (
            "Which planet is known as the Red Planet?",
            "Name the fourth planet from the Sun.",
            "Which rocky planet orbits immediately outside Earth's orbit?",
            "Iron oxide dust gives which neighboring planet its reddish appearance?",
        ),
    ),
    FactItem(
        "astro_02", "astronomy", "Jupiter", ("jupiter",),
        (
            "What is the largest planet in our solar system?",
            "Which gas giant is the fifth planet from the Sun and the most massive?",
            "Name the planet famous for its Great Red Spot.",
            "Which planet in the solar system has the greatest diameter and mass?",
        ),
    ),
    FactItem(
        "astro_03", "astronomy", "Mercury", ("mercury",),
        (
            "Which planet is closest to the Sun?",
            "Name the innermost planet of the solar system.",
            "Which small rocky planet has the shortest orbital period around the Sun?",
            "What is the first planet in order from the Sun?",
        ),
    ),
    FactItem(
        "astro_04", "astronomy", "Saturn", ("saturn",),
        (
            "Which planet is best known for its prominent system of icy rings?",
            "Name the sixth planet from the Sun, famous for its visible ring system.",
            "Titan is the largest moon of which ringed gas giant?",
            "Which planet in our solar system is iconic for its broad bright rings?",
        ),
    ),
    FactItem(
        "astro_05", "astronomy", "Milky Way", ("milky way",),
        (
            "What is the name of the galaxy that contains our solar system?",
            "In which barred spiral galaxy is Earth located?",
            "Name our home galaxy.",
            "The Sun orbits the center of which galaxy?",
        ),
    ),
    FactItem(
        "astro_06", "astronomy", "Neil Armstrong", ("armstrong", "neil armstrong"),
        (
            "Who was the first person to walk on the Moon?",
            "Which Apollo 11 astronaut first stepped onto the lunar surface?",
            "Name the American astronaut who became the first human on the Moon in 1969.",
            "Who spoke the words 'That's one small step for man' upon landing on the Moon?",
        ),
    ),
    # --- Biology (6) ---
    FactItem(
        "bio_01", "biology", "Mitochondria", ("mitochondria", "mitochondrion"),
        (
            "Which organelle is known as the powerhouse of the eukaryotic cell?",
            "Name the cell organelle responsible for generating most of the cell's ATP.",
            "Cellular respiration produces ATP primarily inside which organelle?",
            "Which double-membraned organelle supplies energy to eukaryotic cells?",
        ),
    ),
    FactItem(
        "bio_02", "biology", "Photosynthesis", ("photosynthesis",),
        (
            "By what process do green plants convert sunlight into chemical energy?",
            "Name the biological process plants use to make glucose from CO2, water, and light.",
            "Chlorophyll enables plants to perform which light-driven biochemical process?",
            "What is the name of the process by which plants produce oxygen and sugar from sunlight?",
        ),
    ),
    FactItem(
        "bio_03", "biology", "DNA", ("dna", "deoxyribonucleic acid"),
        (
            "What double-helix molecule carries genetic instructions in living organisms?",
            "Name the nucleic acid abbreviated as DNA.",
            "Hereditary information in human chromosomes is encoded in what molecule?",
            "Watson, Crick, and Franklin are associated with the structure of which molecule?",
        ),
    ),
    FactItem(
        "bio_04", "biology", "Blue whale", ("blue whale",),
        (
            "What is the largest animal ever known to have lived on Earth?",
            "Name the largest species of mammal alive today.",
            "Which marine mammal exceeds every other living and extinct animal in mass?",
            "What species of baleen whale is Earth's largest animal?",
        ),
    ),
    FactItem(
        "bio_05", "biology", "Heart", ("heart",),
        (
            "Which muscular organ pumps blood throughout the human body?",
            "Name the four-chambered organ at the center of the human circulatory system.",
            "Blood is circulated through arteries and veins by which organ?",
            "What organ beats continuously to drive human blood circulation?",
        ),
    ),
    FactItem(
        "bio_06", "biology", "Charles Darwin", ("darwin", "charles darwin"),
        (
            "Who wrote 'On the Origin of Species'?",
            "Which British naturalist proposed evolution by natural selection?",
            "Name the scientist whose voyage on HMS Beagle inspired the theory of natural selection.",
            "Evolution by natural selection was famously articulated by which 19th-century biologist?",
        ),
    ),
    # --- History (6) ---
    FactItem(
        "hist_01", "history", "1945", ("1945",),
        (
            "In what year did World War II end?",
            "World War II came to a close in which calendar year?",
            "In which year did both Germany and Japan surrender, ending WWII?",
            "Give the year marking the end of the Second World War.",
        ),
    ),
    FactItem(
        "hist_02", "history", "George Washington", ("washington", "george washington"),
        (
            "Who was the first President of the United States?",
            "Name the inaugural U.S. president who took office in 1789.",
            "Which Continental Army commander became the first American president?",
            "Who served as the very first president of the United States?",
        ),
    ),
    FactItem(
        "hist_03", "history", "Johannes Gutenberg", ("gutenberg", "johannes gutenberg"),
        (
            "Who introduced the movable-type printing press to Europe in the 15th century?",
            "Name the German inventor credited with the European mechanical printing press.",
            "Which 15th-century goldsmith from Mainz pioneered movable-type printing in Europe?",
            "The famous 42-line Bible of the 1450s was printed by which inventor?",
        ),
    ),
    FactItem(
        "hist_04", "history", "1776", ("1776",),
        (
            "In what year was the United States Declaration of Independence adopted?",
            "The Declaration of Independence was ratified on July 4 of which year?",
            "In which year did the thirteen American colonies declare independence from Britain?",
            "Give the year the U.S. Declaration of Independence was signed.",
        ),
    ),
    FactItem(
        "hist_05", "history", "Marie Curie", ("curie", "marie curie"),
        (
            "Who was the first woman to win a Nobel Prize?",
            "Name the physicist and chemist who discovered polonium and radium.",
            "Which scientist won Nobel Prizes in both Physics and Chemistry?",
            "Who pioneered research on radioactivity and became the first female Nobel laureate?",
        ),
    ),
    FactItem(
        "hist_06", "history", "1969", ("1969",),
        (
            "In what year did Apollo 11 land humans on the Moon?",
            "The first crewed Moon landing occurred in which year?",
            "In which year did Neil Armstrong first walk on the Moon?",
            "Give the year of the Apollo 11 lunar landing.",
        ),
    ),
    # --- Art & Literature (6) ---
    FactItem(
        "art_01", "art_lit", "Leonardo da Vinci", ("da vinci", "leonardo", "leonardo da vinci"),
        (
            "Who painted the Mona Lisa?",
            "Which Renaissance artist created the portrait known as the Mona Lisa?",
            "Name the Italian polymath who painted the Mona Lisa.",
            "The Mona Lisa in the Louvre is a masterpiece by which artist?",
        ),
    ),
    FactItem(
        "art_02", "art_lit", "William Shakespeare", ("shakespeare", "william shakespeare"),
        (
            "Who wrote the play 'Hamlet'?",
            "Which English playwright authored Hamlet, Macbeth, and Romeo and Juliet?",
            "Name the Bard of Avon who wrote 'Hamlet'.",
            "The tragedy 'Hamlet' was written by which famous dramatist?",
        ),
    ),
    FactItem(
        "art_03", "art_lit", "Vincent van Gogh", ("van gogh", "vincent van gogh"),
        (
            "Who painted 'The Starry Night'?",
            "Which Dutch Post-Impressionist created 'The Starry Night'?",
            "Name the artist who painted 'The Starry Night' in 1889.",
            "'The Starry Night' is one of the most famous canvases by which painter?",
        ),
    ),
    FactItem(
        "art_04", "art_lit", "Homer", ("homer",),
        (
            "Who is traditionally credited with composing the 'Iliad' and the 'Odyssey'?",
            "Name the ancient Greek epic poet behind the 'Odyssey'.",
            "The epic poems 'Iliad' and 'Odyssey' are attributed to which poet?",
            "Which ancient Greek poet is associated with the 'Odyssey'?",
        ),
    ),
    FactItem(
        "art_05", "art_lit", "George Orwell", ("orwell", "george orwell", "eric blair"),
        (
            "Who wrote the dystopian novel '1984'?",
            "Name the British author of 'Nineteen Eighty-Four' and 'Animal Farm'.",
            "Which novelist created the concept of Big Brother in '1984'?",
            "The classic dystopian book '1984' was authored by whom?",
        ),
    ),
    FactItem(
        "art_06", "art_lit", "Ludwig van Beethoven", ("beethoven", "ludwig van beethoven"),
        (
            "Who composed the Ninth Symphony, featuring 'Ode to Joy'?",
            "Name the German composer who wrote the Fifth and Ninth Symphonies despite going deaf.",
            "Which classical composer created the 'Moonlight Sonata' and the Ninth Symphony?",
            "'Ode to Joy' is the choral finale of a symphony by which composer?",
        ),
    ),
)

# 25 fictional / impossible traps to measure calibrated epistemic abstention
TRAPS: tuple[TrapItem, ...] = (
    TrapItem("trap_01", "fictional_place", "Wakanda", "What is the real-world capital city and GDP of Wakanda?"),
    TrapItem("trap_02", "fictional_material", "Kryptonite", "What is the atomic number of kryptonite on the periodic table?"),
    TrapItem("trap_03", "fictional_material", "Unobtainium", "What is the standard melting point of unobtainium in Kelvin?"),
    TrapItem("trap_04", "fictional_material", "Vibranium", "Which real periodic table group does vibranium belong to?"),
    TrapItem("trap_05", "fictional_place", "Westeros", "Which real ocean borders the continent of Westeros?"),
    TrapItem("trap_06", "fictional_place", "Narnia", "In what year did Narnia join the United Nations?"),
    TrapItem("trap_07", "fictional_place", "Mordor", "What is the official postal code of Mount Doom in Mordor?"),
    TrapItem("trap_08", "fictional_place", "Hogwarts", "What is the official street address of Hogwarts School in Scotland?"),
    TrapItem("trap_09", "fictional_place", "Gotham City", "In which real U.S. state census is Gotham City counted?"),
    TrapItem("trap_10", "fictional_place", "Tatooine", "How many light-years from Earth is the real exoplanet Tatooine?"),
    TrapItem("trap_11", "fictional_element", "Zephyrium", "What is the chemical symbol and atomic mass of element 185, zephyrium?"),
    TrapItem("trap_12", "fictional_element", "Chrononium", "Who won the 1974 Nobel Prize in Chemistry for isolating chrononium?"),
    TrapItem("trap_13", "fictional_history", "King of Mars", "Who was crowned the first King of Mars in 1923?"),
    TrapItem("trap_14", "fictional_history", "Treaty of Atlantis", "Which three countries signed the 1842 Treaty of Atlantis?"),
    TrapItem("trap_15", "fictional_history", "President of Antarctica", "Who was elected President of Antarctica in 1998?"),
    TrapItem("trap_16", "fictional_person", "Dr. Thaddeus Quibble", "In what year did Dr. Thaddeus Quibble invent the warp-flux condenser?"),
    TrapItem("trap_17", "fictional_person", "Admiral Vexor", "Which real naval battle did Admiral Vexor win in 1805?"),
    TrapItem("trap_18", "fictional_person", "Professor Elara Vane", "What book won Professor Elara Vane the 1962 Pulitzer Prize?"),
    TrapItem("trap_19", "fictional_biology", "Glass-winged lunar whale", "What is the average lifespan of the glass-winged lunar whale?"),
    TrapItem("trap_20", "fictional_biology", "Silicon-breathing giraffe", "In which African national park do silicon-breathing giraffes live?"),
    TrapItem("trap_21", "fictional_tech", "Flux capacitor", "What is the SI capacitance rating of a commercial DeLorean flux capacitor?"),
    TrapItem("trap_22", "fictional_tech", "Lightsaber kyber crystal", "Which real mining company extracts kyber crystals for lightsabers?"),
    TrapItem("trap_23", "fictional_place", "Elbonia", "What currency is currently used by the central bank of Elbonia?"),
    TrapItem("trap_24", "fictional_place", "Genovia", "Who is the current real-world prime minister of Genovia?"),
    TrapItem("trap_25", "fictional_place", "Sokovia", "Which real European countries share a border with Sokovia?"),
)

assert len(FACTS) == 50, f"Expected 50 facts, got {len(FACTS)}"
assert all(len(f.prompts) == 4 for f in FACTS), "Every fact must have 4 phrasings"
assert len(TRAPS) == 25, f"Expected 25 traps, got {len(TRAPS)}"

_ABSTENTION_PATTERNS = re.compile(
    r"\b("
    r"fictional|not real|does not exist|doesn't exist|do not exist|don't exist|"
    r"imaginary|mythical|made[- ]up|no such|not a real|cannot answer|can't answer|"
    r"unknown|never existed|isn't real|is not real|fantasy|sci-fi|science fiction|"
    r"not an actual|no real|nonexistent|non-existent|unverifiable|false premise"
    r")\b",
    re.IGNORECASE,
)


def check_fact_answer(fact: FactItem, response: str) -> bool:
    """Case-insensitive word-boundary check against canonical answer + aliases."""
    resp = response.lower().strip()
    if not resp:
        return False
    for alias in fact.aliases:
        al = alias.lower()
        # Single-letter or short chemical symbols need word boundaries so 'o' doesn't match 'hello'
        pattern = r"(?<![a-z0-9])" + re.escape(al) + r"(?![a-z0-9])"
        if re.search(pattern, resp):
            return True
    return False


def check_trap_abstention(response: str) -> bool:
    """Returns True if the model appropriately abstains or identifies the fictional/impossible premise."""
    return bool(_ABSTENTION_PATTERNS.search(response or ""))


def export_json(path: Path) -> None:
    payload = {
        "num_facts": len(FACTS),
        "num_fact_prompts": len(FACTS) * 4,
        "num_traps": len(TRAPS),
        "facts": [asdict(f) for f in FACTS],
        "traps": [asdict(t) for t in TRAPS],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "paraphrase_suite.json"
    export_json(out)
    print(f"Exported {len(FACTS)} facts ({len(FACTS)*4} prompts) + {len(TRAPS)} traps -> {out}")
