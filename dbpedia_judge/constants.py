"""
DBpedia Ontology Classes Definition

This module contains the hierarchical structure of DBpedia ontology classes
used for classifying Wikipedia articles.
"""

# Level 2 classes (broader categories)
CHOSEN_CATEGORIES = [
    "Activity", "PersonAgent", "Algorithm", "AnatomicalStructure", "ArchitecturalStructure",
    "Award", "Biomolecule", "ChemicalSubstance", "Device", "Disease", "EthnicGroup",
    "Event", "Food", "Language", "MeanOfTransportation", "Organization", "Place", "Species",
    "TimePeriod", "TopicalConcept", "UnitOfWork", "Work"
]

# Alias for backwards compatibility
LEVEL_2_CLASSES = CHOSEN_CATEGORIES

# Level 3 classes (more specific, organized by parent)
LEVEL_3_CLASSES = {
    "Activity": ["Game", "Sales", "Sport"],

    "PersonAgent": ["Deity", "Family", "FictionalCharacter", "Person"],

    "ArchitecturalStructure": [
        "AmusementParkAttraction", "Arena", "Building", "Infrastructure", "MilitaryStructure",
        "Mill", "Monument", "SportFacility", "Square", "Tower", "Tunnel", "Zoo"
    ],

    "Award": ["Decoration", "NobelPrize"],

    "Biomolecule": ["Enzyme", "Gene", "Hormone", "Lipid", "Polysaccharide", "Protein"],

    "ChemicalSubstance": ["ChemicalCompound", "ChemicalElement", "Drug", "Mineral"],

    "Device": [
        "Battery", "Camera", "Engine", "InformationAppliance", "Instrument",
        "MobilePhone", "Robot", "Weapon"
    ],

    "Event": [
        "Competition", "LifeCycleEvent", "NaturalEvent", "Outbreak",
        "PenaltyShootOut", "SocietalEvent"
    ],

    "Food": ["Beverage", "Cheese"],

    "MeanOfTransportation": [
        "Aircraft", "Automobile", "Locomotive", "MilitaryVehicle", "Motorcycle",
        "On-SiteTransportation", "Rocket", "Ship", "SpaceShuttle", "SpaceStation",
        "Spacecraft", "Train", "TrainCarriage", "Tram"
    ],
    
    "Organization": [
        "Employer", "Organisation", "Company", "EducationalInstitution", "GovernmentalOrganization",
    ],

    "Place": [
        "CelestialBody", "Cemetery", "ConcentrationCamp", "CountrySeat", "Garden",
        "HistoricPlace", "Mine", "NaturalPlace", "Park", "PopulatedPlace",
        "ProtectedArea", "SiteOfSpecialScientificInterest", "WineRegion",
        "WorldHeritageSite"
    ],

    "Species": ["Archaea", "Bacteria", "Eukaryote"],

    "TimePeriod": [
        "CareerStation", "GeologicalPeriod", "HistoricalPeriod", "PeriodOfArtisticStyle",
        "PrehistoricalPeriod", "ProtohistoricalPeriod", "Reign", "Tenure", "Year",
        "YearInSpaceflight"
    ],

    "TopicalConcept": [
        "AcademicSubject", "CardinalDirection", "Fashion", "Genre", "Ideology",
        "MathematicalConcept", "PhilosophicalConcept", "PoliticalConcept",
        "ScientificConcept", "Standard", "SystemOfLaw", "Tax", "Taxon",
        "TheologicalConcept", "Type"
    ],

    "Work": [
        "Artwork", "CollectionOfValuables", "Database", "Document", "Film",
        "LineOfFashion", "MusicalWork", "RadioProgram", "Software",
        "TelevisionEpisode", "TelevisionSeason", "TelevisionShow", "Website",
        "WrittenWork"
    ]
}

# Full ontology description for the LLM prompt
ONTOLOGY_DESCRIPTION = """DBpedia Ontology - Level 2 Classes:

1. Activity - Games, Sports, Sales activities
   Examples: Chess (Game), Football (Sport), Auction (Sales)

2. PersonAgent - People, Fictional characters, Deities
   Examples: Albert Einstein (Person), Microsoft (Organisation), Harry Potter (FictionalCharacter)

3. Algorithm - Computational procedures and algorithms

4. AnatomicalStructure - Body parts and anatomical features

5. ArchitecturalStructure - Buildings, Monuments, Towers, Arenas, Infrastructure
   Examples: Eiffel Tower, Colosseum, Brooklyn Bridge

6. Award - Prizes, Decorations, Nobel Prizes

7. Biomolecule - Enzymes, Genes, Proteins, Hormones

8. ChemicalSubstance - Chemical Compounds, Elements, Drugs, Minerals

9. Device - Cameras, Engines, Instruments, Mobile Phones, Weapons, Batteries, Robots
   Examples: iPhone, AK-47, Piano

10. Disease - Medical conditions and illnesses

11. EthnicGroup - Ethnic and cultural groups

12. Event - Competitions, Natural Events, Societal Events, Life Cycle Events
    Examples: World War II, Olympic Games, Earthquake

13. Food - Foods, Beverages, Cheese
    Examples: Pizza, Wine, Cheddar

14. Language - Spoken and written languages

15. MeanOfTransportation - Aircraft, Automobiles, Ships, Trains, Spacecraft, Motorcycles
    Examples: Boeing 747, Tesla Model S, Titanic
    
16. Organization - Companies, Educational Institutions, Governmental Organizations, groups of people.

17. Place - Cities, Countries, Natural Places, Celestial Bodies, Parks
    Examples: Paris, Mount Everest, Mars

18. Species - Biological species (Archaea, Bacteria, Eukaryotes)

19. TimePeriod - Historical periods, Geological periods, Years, Reigns

20. TopicalConcept - Academic Subjects, Ideologies, Genres, Mathematical/Scientific/Philosophical Concepts

21. UnitOfWork - Work units and measurements

22. Work - Artworks, Films, Musical Works, Software, TV Shows, Written Works, Databases
    Examples: Mona Lisa (Artwork), Star Wars (Film), Beethoven's 5th (MusicalWork), Linux (Software)
"""

SYSTEM_PROMPT = f"""You are a precise classifier for Wikipedia articles using the DBpedia ontology.

{ONTOLOGY_DESCRIPTION}

Your task:
1. Analyze the given Wikipedia article title and content snippet
2. Determine which Level 2 classes from the list above apply to this article
3. An article can belong to multiple classes if truly applicable
4. Return ONLY a comma-separated list of the applicable Level 2 class names
5. Return at least one class, typically 1-2 classes that best describe the page

Examples:
- "Albert Einstein" (physicist biography) -> PersonAgent
- "World War II" (historical conflict) -> Event
- "Association football" (sport) -> Activity
- "Eiffel Tower" (landmark in Paris) -> ArchitecturalStructure
- "Python (programming language)" (software/language) -> Work
- "The Beatles" (music band) -> Organization, Work
- "Pizza" (Italian dish) -> Food
- "iPhone" (smartphone) -> Device
- "Boeing 747" (commercial aircraft) -> MeanOfTransportation
- "Paris" (capital of France) -> Place
- "Insulin" (hormone) -> Biomolecule
- "Super Bowl LVIII" (sporting event) -> Event, Activity

Be concise and accurate. Return only the class names as a comma-separated list."""
