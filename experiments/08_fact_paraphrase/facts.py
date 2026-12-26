"""The fact bank for 08_fact_paraphrase: hand-written Latin paraphrases.

Every fact the minimal-pairs suite tests (plus the distractor entities its
"bad" sentences use) appears here as MANY distinct surface forms:

  * declarative kernels — complete sentences, hand-written word-order and
    verb variants (Latin's free word order makes these genuinely different
    token sequences, not punctuation shuffles)
  * question/answer pairs — the retrieval direction a chat model needs
  * short biography passages — entity-dense context, several variants
  * contrast sentences — "X did A; Y, by contrast, did B", aimed straight
    at the observed failure mode (the model retrieving SOME famous-Roman
    biography rather than the right one)

Mechanical wrappers (quod-clauses, "ut omnes sciunt") multiply the kernels
further; they are register-appropriate for a corpus that is half medieval
and Christian Latin.

All forms are hand-written rather than composed from morphology tables, so
there is no stem logic to get wrong. The exact sentences of the eval suite
(both good and bad) are excluded downstream by make_data.py.
"""

from __future__ import annotations

# --------------------------------------------------------------------------- #
# declarative kernels: fact key -> list of full-sentence variants
# --------------------------------------------------------------------------- #

KERNELS: dict[str, list[str]] = {
    "vergilius_aeneis": [
        "Vergilius Aeneida scripsit.",
        "Aeneida Vergilius scripsit.",
        "Vergilius scripsit Aeneida.",
        "Aeneis a Vergilio scripta est.",
        "Vergilius poeta Aeneida composuit.",
        "Auctor Aeneidos Vergilius est.",
        "Vergilius, poeta Mantuanus, Aeneida composuit.",
        "Aeneis carmen est quod Vergilius scripsit.",
        "Vergilius carmen de Aenea scripsit, quod Aeneis vocatur.",
        "Publius Vergilius Maro Aeneida scripsit.",
    ],
    "vergilius_georgica": [
        "Vergilius Georgica scripsit.",
        "Georgica Vergilius scripsit.",
        "Vergilius etiam Georgica composuit.",
        "Georgica a Vergilio scripta sunt.",
        "Vergilius Georgica de agricultura scripsit.",
        "Auctor Georgicorum Vergilius est.",
        "Vergilius carmen de agris scripsit, quod Georgica vocatur.",
    ],
    "ovidius_metamorphoses": [
        "Ovidius Metamorphoses scripsit.",
        "Metamorphoses Ovidius scripsit.",
        "Ovidius scripsit Metamorphoses.",
        "Metamorphoses ab Ovidio scriptae sunt.",
        "Ovidius poeta Metamorphoses composuit.",
        "Auctor Metamorphoseon Ovidius est.",
        "Ovidius carmen de mutatis formis scripsit, quod Metamorphoses vocatur.",
        "Publius Ovidius Naso Metamorphoses scripsit.",
    ],
    "ovidius_exilium": [
        "Ovidius in exsilium missus est.",
        "In exsilium missus est Ovidius.",
        "Ovidius ab Augusto in exsilium pulsus est.",
        "Ovidius Tomos in exsilium relegatus est.",
        "Ovidius poeta in exsilio ad Pontum vixit et ibi mortuus est.",
        "Augustus Ovidium in exsilium misit.",
        "Ovidius, Metamorphoseon auctor, in exsilium actus est.",
    ],
    "romulus_roma": [
        "Romulus Romam condidit.",
        "Romam Romulus condidit.",
        "Roma a Romulo condita est.",
        "Romulus urbem Romam condidit.",
        "Conditor urbis Romae Romulus fuit.",
        "Romulus primus rex Romanorum urbem condidit.",
        "Romulus, Martis filius, Romam condidit.",
        "Urbs Roma a Romulo nomen accepit.",
    ],
    "lupa_romulus_remus": [
        "Lupa Romulum et Remum nutrivit.",
        "Romulum et Remum lupa nutrivit.",
        "Lupa geminos Romulum et Remum lacte aluit.",
        "Romulus et Remus a lupa nutriti sunt.",
        "Gemini Romulus et Remus a lupa alti sunt.",
        "Lupa infantes Romulum Remumque in ripa Tiberis invenit et nutrivit.",
    ],
    "caesar_gallia": [
        "Caesar Galliam subegit.",
        "Galliam Caesar subegit.",
        "Caesar Galliam vicit.",
        "Gallia a Caesare subacta est.",
        "Caesar imperator totam Galliam bello domuit.",
        "Caesar Galliam decem annis subegit.",
        "Gaius Iulius Caesar Galliam subegit.",
        "Caesar bellum Gallicum gessit et Galliam vicit.",
        "Caesar de bello Gallico commentarios scripsit, nam ipse Galliam subegerat.",
    ],
    "caesar_idus": [
        "Caesar Idibus Martiis occisus est.",
        "Idibus Martiis Caesar occisus est.",
        "Caesar Idibus Martiis in curia interfectus est.",
        "Caesar a coniuratis Idibus Martiis necatus est.",
        "Idibus Martiis coniurati Caesarem occiderunt.",
        "Caesar dictator Idibus Martiis a Bruto et Cassio occisus est.",
    ],
    "caesar_imperator": [
        "Caesar imperator et dictator Romanus fuit.",
        "Caesar dux belli clarissimus fuit, non orator.",
        "Gaius Iulius Caesar imperator Romanus fuit.",
        "Caesar exercitus duxit et bella gessit.",
        "Caesar dictator populi Romani fuit.",
        "Caesar imperator fuit; Cicero autem orator.",
    ],
    "hannibal_alpes": [
        "Hannibal cum elephantis Alpes transiit.",
        "Alpes cum elephantis Hannibal transiit.",
        "Hannibal Alpes cum elephantis superavit.",
        "Hannibal dux Poenorum cum elephantis Alpes transgressus est.",
        "Hannibal Carthaginiensis elephantos trans Alpes in Italiam duxit.",
        "Alpes ab Hannibale cum elephantis transitae sunt.",
        "Hannibal, dux Carthaginiensium, cum exercitu et elephantis Alpes transiit.",
    ],
    "scipio_zama": [
        "Scipio Hannibalem apud Zamam vicit.",
        "Apud Zamam Scipio Hannibalem vicit.",
        "Hannibal apud Zamam a Scipione victus est.",
        "Scipio Africanus Hannibalem proelio apud Zamam superavit.",
        "Scipio apud Zamam de Hannibale triumphavit.",
        "Pugna apud Zamam Scipio Hannibalem fudit.",
    ],
    "seneca_stoicus": [
        "Seneca philosophus Stoicus fuit.",
        "Philosophus Stoicus fuit Seneca.",
        "Seneca philosophiam Stoicam secutus est.",
        "Seneca, philosophus Stoicus, epistulas de moribus scripsit.",
        "Lucius Annaeus Seneca philosophus Stoicus fuit.",
        "Seneca Stoicam disciplinam docuit.",
        "Seneca philosophus fuit, non comicus.",
    ],
    "plautus_comoediae": [
        "Plautus comoedias scripsit.",
        "Comoedias Plautus scripsit.",
        "Plautus scriptor comoediarum fuit.",
        "Comoediae a Plauto scriptae sunt.",
        "Plautus poeta comicus fuit.",
        "Plautus multas comoedias Latinas composuit.",
        "Plautus comicus fuit, non philosophus.",
    ],
    "tacitus_annales": [
        "Tacitus Annales scripsit.",
        "Annales Tacitus scripsit.",
        "Tacitus historicus Annales composuit.",
        "Annales a Tacito scripti sunt.",
        "Auctor Annalium Tacitus est.",
        "Cornelius Tacitus Annales de imperatoribus scripsit.",
        "Tacitus historicus fuit, non comicus.",
    ],
    "iuppiter_rex": [
        "Iuppiter rex deorum est.",
        "Rex deorum Iuppiter est.",
        "Iuppiter deorum omnium rex est.",
        "Iuppiter pater deorum hominumque est.",
        "Summus deorum Iuppiter est.",
        "Iuppiter in Olympo regnat et deis imperat.",
        "Iuppiter rex est, Mercurius autem nuntius deorum.",
    ],
    "neptunus_mare": [
        "Neptunus deus maris est.",
        "Deus maris Neptunus est.",
        "Neptunus mari imperat.",
        "Neptunus deus est qui maria regit.",
        "Maris deus Neptunus est, frater Iovis.",
        "Neptunus undis et fluctibus imperat.",
    ],
    "mars_bellum": [
        "Mars deus belli est.",
        "Deus belli Mars est.",
        "Mars bello praeest.",
        "Mars deus est qui bella regit.",
        "Belli deus Mars est, pater Romuli.",
        "Mars deus belli est, non maris.",
    ],
    "minerva_sapientia": [
        "Minerva dea sapientiae est.",
        "Dea sapientiae Minerva est.",
        "Minerva sapientiae praeest.",
        "Minerva dea est quae sapientiam dat.",
        "Sapientiae dea Minerva est, ex capite Iovis nata.",
        "Minerva dea sapientiae est, Venus autem amoris.",
    ],
    "venus_amor": [
        "Venus dea amoris est.",
        "Dea amoris Venus est.",
        "Venus amori praeest.",
        "Venus dea est quae amorem dat.",
        "Amoris dea Venus est, mater Aeneae.",
        "Venus dea amoris est, non sapientiae.",
    ],
    "augustus_primus": [
        "Augustus primus imperator Romanus fuit.",
        "Primus imperator Romanus Augustus fuit.",
        "Augustus primus omnium imperium Romanum tenuit.",
        "Primus principatum tenuit Augustus.",
        "Augustus, Caesaris heres, primus imperator factus est.",
        "Imperatorum Romanorum primus Augustus fuit.",
        "Augustus primus imperator fuit, non Nero.",
    ],
    "cicero_orator": [
        "Cicero orator clarissimus fuit.",
        "Orator clarissimus fuit Cicero.",
        "Cicero omnium oratorum Romanorum clarissimus fuit.",
        "Cicero orator et consul Romanus fuit.",
        "Marcus Tullius Cicero orator clarissimus fuit.",
        "Cicero orationes et libros de philosophia scripsit.",
        "Cicero orator fuit, non imperator; bella non gessit.",
        "Eloquentia Ciceronis omnium maxima fuit.",
    ],
    "troia_equus": [
        "Troia equo ligneo capta est.",
        "Equo ligneo Troia capta est.",
        "Graeci Troiam equo ligneo ceperunt.",
        "Troia dolo equi lignei cecidit.",
        "Equus ligneus Troiae exitium fuit.",
        "Graeci equum ligneum fecerunt et sic Troiam ceperunt.",
    ],
    "ulixes_ithaca": [
        "Ulixes rex Ithacae fuit.",
        "Rex Ithacae fuit Ulixes.",
        "Ulixes in insula Ithaca regnavit.",
        "Ithacae rex Ulixes erat.",
        "Ulixes, vir callidus, rex Ithacae fuit.",
        "Ulixes rex Ithacae fuit, Achilles autem fortissimus Graecorum.",
    ],
    "tiberis_roma": [
        "Tiberis per Romam fluit.",
        "Per Romam Tiberis fluit.",
        "Flumen Tiberis per urbem Romam fluit.",
        "Roma ad Tiberim sita est.",
        "Tiberis flumen est quod per Romam fluit.",
        "Urbs Roma in ripis Tiberis condita est.",
    ],
    "catullus_lesbia": [
        "Catullus carmina ad Lesbiam scripsit.",
        "Ad Lesbiam Catullus carmina scripsit.",
        "Catullus poeta Lesbiam carminibus amavit.",
        "Carmina ad Lesbiam a Catullo scripta sunt.",
        "Catullus de amore Lesbiae multa carmina composuit.",
        "Lesbia a Catullo carminibus celebrata est.",
    ],
    "horatius_carmina": [
        "Horatius carmina et sermones scripsit.",
        "Horatius poeta lyricus Romanus fuit.",
        "Horatius odas scripsit.",
        "Quintus Horatius Flaccus carmina scripsit.",
        "Horatius in exsilium missus non est; Ovidius autem missus est.",
        "Horatius amicus Maecenatis fuit et carmina scripsit.",
    ],
    "brutus_caesar": [
        "Brutus inter interfectores Caesaris fuit.",
        "Brutus Caesarem cum coniuratis occidit.",
        "Brutus et Cassius Caesarem occiderunt.",
        "Caesar a Bruto et coniuratis occisus est.",
        "Brutus in Caesarem coniuravit.",
    ],
    "nero_imperator": [
        "Nero imperator crudelis fuit.",
        "Nero multos annos post Augustum imperavit.",
        "Nero quintus imperator Romanus fuit, non primus.",
        "Nero imperator matrem suam occidit.",
        "Sub Nerone Roma incendio deleta est.",
        "Nero Senecam magistrum habuit, sed eum mori iussit.",
    ],
    "livius_historia": [
        "Livius historiam populi Romani scripsit.",
        "Titus Livius res gestas Romanorum scripsit.",
        "Livius libros Ab Urbe Condita scripsit.",
        "Livius historicus fuit, non poeta.",
        "Historia Romana a Livio scripta est.",
    ],
    "achilles_troia": [
        "Achilles fortissimus Graecorum apud Troiam fuit.",
        "Achilles Hectorem apud Troiam occidit.",
        "Fortissimus Graecorum Achilles fuit.",
        "Achilles heros belli Troiani fuit.",
        "Achilles rex Ithacae non fuit; Ulixes ibi regnavit.",
    ],
    "mercurius_nuntius": [
        "Mercurius nuntius deorum est.",
        "Nuntius deorum Mercurius est.",
        "Mercurius deorum mandata hominibus fert.",
        "Mercurius nuntius est, non rex deorum.",
        "Mercurius alatus nuntius Iovis est.",
    ],
}

# --------------------------------------------------------------------------- #
# question/answer pairs: the retrieval direction
# --------------------------------------------------------------------------- #

QA: dict[str, list[tuple[str, str]]] = {
    "vergilius_aeneis": [
        ("Quis Aeneida scripsit?", "Vergilius Aeneida scripsit."),
        ("Quis est auctor Aeneidos?", "Auctor Aeneidos Vergilius est."),
        ("Quid scripsit Vergilius?", "Vergilius Aeneida et Georgica scripsit."),
    ],
    "ovidius_metamorphoses": [
        ("Quis Metamorphoses scripsit?", "Ovidius Metamorphoses scripsit."),
        ("Quis est auctor Metamorphoseon?", "Auctor Metamorphoseon Ovidius est."),
        ("Quid scripsit Ovidius?", "Ovidius Metamorphoses scripsit."),
    ],
    "ovidius_exilium": [
        ("Quis poeta in exsilium missus est?", "Ovidius in exsilium missus est."),
        ("Quo Ovidius relegatus est?", "Ovidius Tomos ad Pontum relegatus est."),
    ],
    "romulus_roma": [
        ("Quis Romam condidit?", "Romulus Romam condidit."),
        ("Quis fuit conditor Romae?", "Conditor urbis Romae Romulus fuit."),
        ("Quid fecit Romulus?", "Romulus urbem Romam condidit et primus rex Romanorum fuit."),
    ],
    "lupa_romulus_remus": [
        ("Quis Romulum et Remum nutrivit?", "Lupa Romulum et Remum nutrivit."),
        ("A quo nutriti sunt Romulus et Remus?", "Romulus et Remus a lupa nutriti sunt."),
    ],
    "caesar_gallia": [
        ("Quis Galliam subegit?", "Caesar Galliam subegit."),
        ("Quam terram Caesar subegit?", "Caesar Galliam subegit."),
        ("Quis fuit Caesar?",
         "Gaius Iulius Caesar imperator et dictator Romanus fuit, qui Galliam subegit "
         "et Idibus Martiis occisus est."),
        ("Quid fecit Caesar?",
         "Caesar Galliam subegit, bellum civile gessit et dictator factus est."),
    ],
    "caesar_idus": [
        ("Quando Caesar occisus est?", "Caesar Idibus Martiis occisus est."),
        ("Quis Idibus Martiis occisus est?", "Caesar Idibus Martiis occisus est."),
        ("A quibus Caesar occisus est?", "Caesar a Bruto, Cassio et coniuratis occisus est."),
    ],
    "hannibal_alpes": [
        ("Quis cum elephantis Alpes transiit?", "Hannibal cum elephantis Alpes transiit."),
        ("Quis fuit Hannibal?",
         "Hannibal dux Carthaginiensium fuit, qui cum elephantis Alpes transiit et "
         "Romanos multis proeliis vicit."),
        ("Quid fecit Hannibal?", "Hannibal cum elephantis Alpes transiit et in Italia bellum gessit."),
    ],
    "scipio_zama": [
        ("Quis Hannibalem vicit?", "Scipio Hannibalem apud Zamam vicit."),
        ("Ubi Scipio Hannibalem vicit?", "Scipio Hannibalem apud Zamam vicit."),
        ("Quis fuit Scipio?", "Scipio Africanus imperator Romanus fuit, qui Hannibalem apud Zamam vicit."),
    ],
    "seneca_stoicus": [
        ("Quis fuit Seneca?",
         "Seneca philosophus Stoicus fuit, qui epistulas de moribus scripsit."),
        ("Qualis philosophus fuit Seneca?", "Seneca philosophus Stoicus fuit."),
    ],
    "plautus_comoediae": [
        ("Quis comoedias scripsit?", "Plautus comoedias scripsit."),
        ("Quis fuit Plautus?", "Plautus poeta comicus Romanus fuit, qui multas comoedias scripsit."),
    ],
    "tacitus_annales": [
        ("Quis Annales scripsit?", "Tacitus Annales scripsit."),
        ("Quis fuit Tacitus?", "Tacitus historicus Romanus fuit, qui Annales scripsit."),
    ],
    "iuppiter_rex": [
        ("Quis est rex deorum?", "Iuppiter rex deorum est."),
        ("Quis deorum summus est?", "Iuppiter summus deorum est."),
    ],
    "neptunus_mare": [
        ("Quis est deus maris?", "Neptunus deus maris est."),
        ("Cui rei praeest Neptunus?", "Neptunus mari praeest."),
    ],
    "mars_bellum": [
        ("Quis est deus belli?", "Mars deus belli est."),
        ("Cui rei praeest Mars?", "Mars bello praeest."),
    ],
    "minerva_sapientia": [
        ("Quae est dea sapientiae?", "Minerva dea sapientiae est."),
        ("Cui rei praeest Minerva?", "Minerva sapientiae praeest."),
    ],
    "venus_amor": [
        ("Quae est dea amoris?", "Venus dea amoris est."),
        ("Cui rei praeest Venus?", "Venus amori praeest."),
    ],
    "augustus_primus": [
        ("Quis fuit primus imperator Romanus?", "Augustus primus imperator Romanus fuit."),
        ("Quis fuit Augustus?",
         "Augustus primus imperator Romanus fuit, Caesaris heres, qui diu in pace imperavit."),
    ],
    "cicero_orator": [
        ("Quis fuit orator clarissimus Romanorum?", "Cicero orator clarissimus Romanorum fuit."),
        ("Quis fuit Cicero?",
         "Marcus Tullius Cicero orator clarissimus et consul Romanus fuit, qui orationes "
         "et libros de philosophia scripsit."),
        ("Quid scripsit Cicero?", "Cicero orationes, epistulas librosque de philosophia scripsit."),
    ],
    "troia_equus": [
        ("Quomodo Troia capta est?", "Troia equo ligneo capta est."),
        ("Quae urbs equo ligneo capta est?", "Troia equo ligneo capta est."),
    ],
    "ulixes_ithaca": [
        ("Quis fuit rex Ithacae?", "Ulixes rex Ithacae fuit."),
        ("Quis fuit Ulixes?", "Ulixes rex Ithacae fuit, vir callidus, qui decem annos erravit."),
    ],
    "tiberis_roma": [
        ("Quod flumen per Romam fluit?", "Tiberis per Romam fluit."),
        ("Ubi sita est Roma?", "Roma ad Tiberim sita est."),
    ],
    "catullus_lesbia": [
        ("Quis carmina ad Lesbiam scripsit?", "Catullus carmina ad Lesbiam scripsit."),
        ("Quis fuit Catullus?", "Catullus poeta Romanus fuit, qui carmina ad Lesbiam scripsit."),
    ],
    "horatius_carmina": [
        ("Quis fuit Horatius?", "Horatius poeta lyricus Romanus fuit, qui carmina et sermones scripsit."),
        ("Quid scripsit Horatius?", "Horatius carmina, sermones et epistulas scripsit."),
    ],
    "brutus_caesar": [
        ("Quis fuit Brutus?", "Brutus senator Romanus fuit, qui cum coniuratis Caesarem occidit."),
    ],
    "nero_imperator": [
        ("Quis fuit Nero?", "Nero imperator Romanus crudelis fuit, qui matrem suam occidit."),
    ],
    "livius_historia": [
        ("Quis fuit Livius?", "Titus Livius historicus Romanus fuit, qui libros Ab Urbe Condita scripsit."),
    ],
    "achilles_troia": [
        ("Quis fuit Achilles?", "Achilles fortissimus Graecorum apud Troiam fuit, qui Hectorem occidit."),
    ],
    "mercurius_nuntius": [
        ("Quis est nuntius deorum?", "Mercurius nuntius deorum est."),
    ],
}

# --------------------------------------------------------------------------- #
# short biography passages: entity-dense context, several variants each
# --------------------------------------------------------------------------- #

BIOGRAPHIES: list[str] = [
    # Caesar — the entity the chat model most often misbinds
    "Gaius Iulius Caesar imperator Romanus fuit. Galliam decem annis subegit et "
    "de eo bello commentarios scripsit. Postea bellum civile gessit et dictator "
    "factus est. Idibus Martiis a Bruto, Cassio et aliis coniuratis in curia occisus est.",
    "Caesar dux belli fuit, non orator neque poeta. Galliam armis domuit, Rubiconem "
    "flumen transiit, Pompeium vicit, dictator perpetuus factus est. Coniurati eum "
    "Idibus Martiis occiderunt.",
    # Cicero — the biography the model keeps retrieving for Caesar
    "Marcus Tullius Cicero orator clarissimus Romanorum fuit. Consul coniurationem "
    "Catilinae oppressit. Orationes, epistulas librosque de philosophia scripsit. "
    "Bella non gessit; eloquentia, non armis, rem publicam servavit.",
    "Cicero orator et consul fuit, non imperator. Verba eius in foro et in curia "
    "valebant; exercitus numquam duxit. Multas orationes et libros philosophos scripsit.",
    # Vergilius
    "Publius Vergilius Maro poeta Romanus fuit, Mantuae natus. Bucolica, Georgica "
    "et Aeneida scripsit. Aeneis de Aenea Troiano narrat, qui post Troiam captam "
    "in Italiam venit.",
    "Vergilius poeta fuit, non imperator neque orator. Carmina scripsit: Aeneida, "
    "Georgica, Bucolica. Aetate Augusti vixit et Romae clarissimus poetarum fuit.",
    # Ovidius
    "Publius Ovidius Naso poeta Romanus fuit. Metamorphoses, Amores et Artem "
    "Amatoriam scripsit. Ab Augusto Tomos in exsilium missus est et ibi ad Pontum "
    "mortuus est.",
    # Augustus
    "Augustus, Caesaris heres, primus imperator Romanus fuit. Antonium apud Actium "
    "vicit et rem publicam in principatum convertit. Diu in pace imperavit; sub eo "
    "Vergilius, Horatius et Ovidius carmina scripserunt.",
    # Hannibal
    "Hannibal dux Carthaginiensium fuit. Cum exercitu et elephantis Alpes transiit "
    "et in Italia Romanos apud Cannas vicit. Postremo a Scipione apud Zamam victus est.",
    "Hannibal Poenus Romam armis petivit, non verbis. Alpes cum elephantis transiit; "
    "multa proelia vicit; tandem apud Zamam a Scipione superatus est.",
    # Seneca
    "Lucius Annaeus Seneca philosophus Stoicus fuit, magister Neronis. Epistulas "
    "de moribus et tragoedias scripsit. Nero eum mori iussit.",
]

# --------------------------------------------------------------------------- #
# contrast sentences: explicit disambiguation between confusable entities
# --------------------------------------------------------------------------- #

CONTRASTS: list[str] = [
    "Vergilius Aeneida scripsit, Ovidius autem Metamorphoses.",
    "Aeneida scripsit Vergilius, non Ovidius.",
    "Metamorphoses scripsit Ovidius, non Vergilius neque Caesar.",
    "Caesar imperator fuit, Cicero orator, Vergilius poeta.",
    "Galliam subegit Caesar, non Cicero; Cicero enim orator fuit, non dux.",
    "Caesar bella gessit; Cicero orationes habuit; Vergilius carmina scripsit.",
    "Romam condidit Romulus, non Cicero neque Caesar.",
    "Alpes transiit Hannibal, non Cicero; Hannibal enim dux Poenorum fuit.",
    "Comoedias scripsit Plautus, Annales autem Tacitus.",
    "Plautus comicus fuit, Tacitus historicus, Seneca philosophus.",
    "Rex deorum Iuppiter est, non Mercurius; Mercurius nuntius est.",
    "Deus maris Neptunus est, deus belli Mars.",
    "Minerva sapientiae dea est, Venus amoris.",
    "Primus imperator Augustus fuit, non Nero; Nero multo post imperavit.",
    "Orator clarissimus Cicero fuit, non Hannibal; Hannibal dux belli fuit.",
    "Troia equo ligneo capta est, non Roma.",
    "Rex Ithacae Ulixes fuit, non Achilles.",
    "Idibus Martiis occisus est Caesar, non Augustus.",
    "Hannibalem apud Zamam vicit Scipio, non Brutus.",
    "Romulum et Remum nutrivit lupa, non aquila.",
    "Per Romam fluit Tiberis, non Rhenus.",
    "Carmina ad Lesbiam scripsit Catullus, non Livius.",
    "In exsilium missus est Ovidius, non Horatius.",
    "Georgica scripsit Vergilius, non Plautus.",
    "Quis fuit Caesar? Imperator. Quis fuit Cicero? Orator. Quis fuit Vergilius? Poeta.",
]

# --------------------------------------------------------------------------- #
# mechanical wrappers: register-appropriate frames that multiply the kernels
# --------------------------------------------------------------------------- #

# Kernels keep their casing inside the frame: most begin with a proper noun
# ("...quod Caesar Galliam subegit"), and lowercasing those would be
# systematically wrong, while an occasional mid-sentence capital on a common
# noun is harmless.
WRAPPERS = [
    lambda s: s,
    lambda s: f"Notum est quod {s}",
    lambda s: f"Omnes sciunt quod {s}",
    lambda s: f"Scriptores tradunt quod {s}",
    lambda s: f"Ut legimus, {s}",
]
