"use strict";
const fs   = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun,
  HeadingLevel, AlignmentType, LevelFormat,
} = require("docx");

const COURBE = path.join(__dirname, "..", "courbe");
const DIMS   = JSON.parse(fs.readFileSync(path.join(__dirname, "img_dims.json"), "utf8"));
const OUT    = path.join(__dirname, "Rapport_MLP.docx");

// A4, margins 2cm (1134 DXA each side)
// Target display width: 600px (fits A4 content comfortably)
const TARGET_W = 600;

function imgFile(expId, metric) {
  // handle both dash and underscore naming (e.g. e00-epoch_ibmap vs e00_epoch_ibmap)
  const dash = `${expId}-epoch_${metric}.png`;
  const under = `${expId}_epoch_${metric}.png`;
  if (fs.existsSync(path.join(COURBE, dash))) return dash;
  if (fs.existsSync(path.join(COURBE, under))) return under;
  return null;
}

function img(filename, caption) {
  const fullPath = path.join(COURBE, filename);
  const data = fs.readFileSync(fullPath);
  const [nw, nh] = DIMS[filename] || [1200, 490];
  const dispW = TARGET_W;
  const dispH = Math.round(dispW * nh / nw);
  const children = [];
  children.push(new ImageRun({
    type: "png", data,
    transformation: { width: dispW, height: dispH },
    altText: { title: caption, description: caption, name: filename },
  }));
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 80, after: 30 },
    children,
  });
}

function caption(text) {
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 0, after: 120 },
    children: [new TextRun({ text, italics: true, size: 18, font: "Arial", color: "666666" })],
  });
}

function h1(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_1,
    spacing: { before: 320, after: 120 },
    children: [new TextRun({ text, bold: true, size: 36, font: "Arial", color: "1F3864" })],
  });
}

function h2(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_2,
    spacing: { before: 280, after: 100 },
    children: [new TextRun({ text, bold: true, size: 28, font: "Arial", color: "2E75B6" })],
  });
}

function labelPara(label, text) {
  return new Paragraph({
    alignment: AlignmentType.BOTH,
    spacing: { before: 80, after: 80, line: 276, lineRule: "auto" },
    children: [
      new TextRun({ text: label + " ", bold: true, size: 24, font: "Arial" }),
      new TextRun({ text, size: 24, font: "Arial" }),
    ],
  });
}

function p(text) {
  return new Paragraph({
    alignment: AlignmentType.BOTH,
    spacing: { before: 60, after: 60, line: 276, lineRule: "auto" },
    children: [new TextRun({ text, size: 24, font: "Arial" })],
  });
}

function bullet(text) {
  return new Paragraph({
    numbering: { reference: "bullets", level: 0 },
    spacing: { before: 40, after: 40 },
    children: [new TextRun({ text, size: 24, font: "Arial" })],
  });
}

function spacer() {
  return new Paragraph({ children: [new TextRun("")], spacing: { before: 40, after: 40 } });
}

// Insert all 7 curves for one experiment
function curves(eid) {
  const metrics = [
    ["loss",              "Loss (train / validation)"],
    ["ibmap",             "IB-mAP (val)"],
    ["rank1",             "Rank@1 (val)"],
    ["rank5",             "Rank@5 (val)"],
    ["rank10",            "Rank@10 (val)"],
    ["identity_ap_p10",   "Identity AP p10 (val)"],
    ["identity_ap_std",   "Identity AP std (val)"],
  ];
  const elems = [];
  elems.push(new Paragraph({
    spacing: { before: 100, after: 60 },
    children: [new TextRun({ text: "Courbes TensorBoard :", bold: true, size: 24, font: "Arial" })],
  }));
  for (const [metric, label] of metrics) {
    const fname = imgFile(eid, metric);
    if (!fname) { console.warn(`Missing: ${eid} ${metric}`); continue; }
    elems.push(img(fname, label));
    elems.push(caption(label));
  }
  return elems;
}

// ── Experiment data ──
const EXPERIMENTS = [
  {
    id: "e00",
    title: "E00 – Baseline : Dense(512, ReLU) → emb=64, Adam lr=1e-3",
    arch: "MLP : Rescaling → Flatten → Dense(512, ReLU) → Dense(64, emb) → Dense(num_classes). Optimiseur : Adam lr=1e-3, batch_size=64, max 100 epochs, early stopping patience=15.",
    hypo: "Établir un point de référence minimal avant toute modification. Une seule couche cachée, sans régularisation, avec les hyperparamètres par défaut d'Adam. Toutes les expériences suivantes seront comparées à ce baseline.",
    metrics: "IB-mAP moyen = 0.393 ± 0.023 | Rank@1 = 0.592 ± 0.061",
    conclusion: "Le baseline atteint un score IB-mAP de 0.393 avec une variance modérée entre seeds (std=0.023), ce qui indique une bonne reproductibilité. Les courbes de loss convergent de manière stable et l'IB-mAP s'améliore progressivement avant de plafonner. Ce score servira de référence pour évaluer l'impact de chaque modification dans les expériences suivantes.",
  },
  {
    id: "e01",
    title: "E01 – Activation Tanh : remplacement de ReLU par Tanh",
    arch: "Identique à E00 mais activation = Tanh dans la couche Dense(512).",
    hypo: "Tester si la fonction d'activation a un impact sur la qualité de ré-identification. Tanh est une alternative classique à ReLU mais sujette à la saturation pour les grandes valeurs d'entrée, ce qui peut freiner la propagation du gradient.",
    metrics: "IB-mAP moyen = 0.182 ± 0.014 | Rank@1 = 0.242 ± 0.049",
    conclusion: "La dégradation est massive : -0.211 par rapport au baseline E00. Tanh produit des performances nettement inférieures sur cette architecture. Le phénomène de saturation de Tanh bloque les gradients pour les activations éloignées de zéro, empêchant le modèle d'apprendre des représentations discriminantes. L'early stopping s'active rapidement, confirmant que l'apprentissage stagne. ReLU est retenue comme activation de référence pour toutes les expériences suivantes.",
  },
  {
    id: "e02",
    title: "E02 – Learning rate élevé : Adam lr=1e-2",
    arch: "Identique à E00 mais lr=1e-2 (10 fois plus élevé que le baseline).",
    hypo: "Tester si un learning rate plus agressif accélère la convergence ou améliore les performances finales. Un LR élevé peut permettre d'explorer plus vite l'espace des paramètres mais risque de rendre l'optimisation instable.",
    metrics: "IB-mAP moyen = 0.200 ± 0.007 | Rank@1 = 0.092 ± 0.017",
    conclusion: "lr=1e-2 est clairement trop élevé : l'IB-mAP chute à 0.200 (-0.193 vs E00) avec une variance très faible, ce qui signifie que toutes les seeds échouent de la même façon. Le modèle oscille autour des minima sans converger proprement, et l'early stopping s'active très tôt. Le rank@1 de 0.092 confirme que le modèle n'apprend pas de représentations utiles. lr=1e-3 reste le meilleur choix pour Adam sur cette architecture.",
  },
  {
    id: "e03",
    title: "E03 – Learning rate faible : Adam lr=1e-4",
    arch: "Identique à E00 mais lr=1e-4 (10 fois plus faible). Early stopping patience portée à 20 époques pour compenser la convergence plus lente.",
    hypo: "Tester si un learning rate plus faible produit une convergence plus douce et potentiellement un meilleur optimum, au prix d'une convergence plus lente. lr=1e-4 est souvent utilisé pour les fine-tunings ou les phases finales d'apprentissage.",
    metrics: "IB-mAP moyen = 0.345 ± 0.024 | Rank@1 = 0.542 ± 0.046",
    conclusion: "lr=1e-4 produit une convergence plus stable que lr=1e-2 mais reste inférieur au baseline E00 (0.345 vs 0.393). Avec 100 époques maximum, le modèle n'a peut-être pas encore atteint son optimum final. Les courbes de loss montrent une descente régulière et lente. La conclusion est que lr=1e-3 est le meilleur compromis vitesse/stabilité parmi les trois valeurs testées. Il est retenu comme learning rate de référence pour la suite.",
  },
  {
    id: "e04",
    title: "E04 – SGD avec momentum : SGD lr=1e-2, momentum=0.9",
    arch: "Identique à E00 mais optimiseur SGD avec momentum=0.9 et lr=1e-2. Ce réglage est celui qui fonctionnait le mieux dans les expériences CNN du collègue.",
    hypo: "Les expériences CNN ont montré que SGD avec momentum est très efficace pour les architectures convolutionnelles. Tester si ce même optimiseur est compétitif face à Adam pour un MLP.",
    metrics: "IB-mAP moyen = 0.238 ± 0.034 | Rank@1 = 0.267 ± 0.097",
    conclusion: "SGD avec momentum est nettement inférieur à Adam sur le MLP (0.238 vs 0.393) et présente une variance élevée (rank@1 std=0.097), indiquant une sensibilité importante à la seed. Contrairement aux CNN où SGD+momentum apportait un gain significatif, les couches denses bénéficient davantage de l'adaptation individuelle du learning rate qu'offre Adam. Ce résultat confirme qu'Adam est l'optimiseur de référence pour cette architecture MLP.",
  },
  {
    id: "e05",
    title: "E05 – Dimension d'embedding : emb=128",
    arch: "Identique à E00 mais emb_dim=128 (au lieu de 64). La couche d'embedding produit des vecteurs de 128 dimensions au lieu de 64.",
    hypo: "L'embedding est le goulot d'étranglement pour la ré-identification : c'est dans cet espace que les similarités cosinus sont calculées. Doubler la dimension pourrait permettre au modèle d'encoder des motifs plus fins et plus discriminants.",
    metrics: "IB-mAP moyen = 0.338 ± 0.079 | Rank@1 = 0.517 ± 0.050",
    conclusion: "Ce résultat est surprenant : malgré une dimension d'embedding plus grande, la performance moyenne (0.338) est inférieure au baseline E00 (0.393). Plus remarquable encore, la variance est très élevée (std=0.079), la plus forte de toutes les expériences. Certaines seeds atteignent de bons scores mais d'autres échouent complètement. Cela suggère qu'avec une seule couche cachée, le modèle manque de capacité pour bien exploiter un embedding de 128 dimensions, et que le résultat dépend fortement de l'initialisation. L'embedding plus grand nécessite une architecture plus profonde ou une meilleure régularisation pour être pleinement exploité.",
  },
  {
    id: "e06",
    title: "E06 – Profondeur : architecture [512, 256], emb=64",
    arch: "Deux couches cachées : Dense(512, ReLU) → Dense(256, ReLU) → Dense(64, emb). Optimiseur Adam lr=1e-3, autres hyperparamètres identiques à E00.",
    hypo: "Tester si l'ajout d'une deuxième couche cachée permet d'apprendre des représentations plus abstraites et plus discriminantes pour la ré-identification. La profondeur est isolée de la dimension d'embedding (emb=64 identique à E00).",
    metrics: "IB-mAP moyen = 0.377 ± 0.017 | Rank@1 = 0.583 ± 0.037",
    conclusion: "L'architecture [512, 256] avec emb=64 est légèrement inférieure au baseline E00 (0.377 vs 0.393) mais présente une variance plus faible (std=0.017 vs 0.023), indiquant une meilleure stabilité inter-seeds. La profondeur seule sans augmenter l'embedding n'améliore pas les performances : la couche supplémentaire n'apporte pas de gain si l'embedding final reste limité à 64 dimensions. Cette expérience montre que la dimension d'embedding est plus critique que la profondeur pour la ré-identification.",
  },
  {
    id: "e07",
    title: "E07 – Profondeur + grande dimension : [512, 256] + emb=128",
    arch: "Deux couches cachées : Dense(512, ReLU) → Dense(256, ReLU) → Dense(128, emb). Combine la profondeur de E06 et la grande dimension d'embedding de E05.",
    hypo: "E05 a montré qu'emb=128 seul est instable. E06 a montré que la profondeur seule ne suffit pas. Tester si la combinaison des deux lève ces limitations et produit de meilleures représentations.",
    metrics: "IB-mAP moyen = 0.364 ± 0.014 | Rank@1 = 0.542 ± 0.046",
    conclusion: "La combinaison profondeur + grande dimension est plus stable que E05 (std=0.014 vs 0.079) mais reste inférieure au baseline E00 (0.364 vs 0.393). L'ajout d'une couche intermédiaire rend l'optimisation plus difficile sans mécanisme de régularisation adapté. Le modèle a du mal à converger vers un bon optimum avec cette configuration. Cette expérience suggère que le problème n'est pas la capacité architecturale mais la stabilité de l'apprentissage, ce qui motive l'exploration de la Batch Normalization.",
  },
  {
    id: "e08",
    title: "E08 – Régularisation Dropout : [512, 256] + emb=128 + dropout=0.3",
    arch: "Architecture E07 ([512, 256], emb=128) avec ajout d'un Dropout(0.3) après chaque couche cachée. 30% des neurones sont masqués aléatoirement à chaque itération.",
    hypo: "E07 montre une performance inférieure à E00. Une hypothèse est que le modèle sur-apprend. Tester si le dropout améliore la généralisation en forçant le réseau à apprendre des représentations plus robustes.",
    metrics: "IB-mAP moyen = 0.262 ± 0.021 | Rank@1 = 0.375 ± 0.037",
    conclusion: "Le dropout dégrade encore les performances (0.262 vs 0.364 pour E07, -0.131 vs E00). Un dropout de 0.3 est trop agressif : masquer 30% des neurones à chaque itération empêche le modèle d'apprendre des représentations stables pour la ré-identification. Le problème de E07 ne vient pas du sur-apprentissage mais d'une difficulté d'optimisation. La Batch Normalization, qui stabilise les activations sans supprimer d'information, semble une piste plus prometteuse.",
  },
  {
    id: "e09",
    title: "E09 – Batch Normalization : [512, 256] + emb=128 + BN",
    arch: "Architecture E07 ([512, 256], emb=128) avec Batch Normalization avant chaque activation ReLU. La BN normalise les activations par mini-batch en soustrayant la moyenne et divisant par l'écart-type, avec des paramètres appris gamma et beta.",
    hypo: "La BN stabilise les distributions d'activations entre les couches, ce qui facilite la propagation du gradient dans les architectures profondes. Tester si la BN permet à l'architecture [512,256]+emb128 d'atteindre son plein potentiel.",
    metrics: "IB-mAP moyen = 0.498 ± 0.030 | Rank@1 = 0.683 ± 0.042",
    conclusion: "La Batch Normalization produit le meilleur résultat de toutes les expériences MLP : IB-mAP = 0.498 (+0.105 vs E00, +0.134 vs E07 sans BN). La BN permet à l'architecture profonde avec grand embedding de pleinement fonctionner en stabilisant les activations entre les couches. Les 5 seeds convergent toutes de manière cohérente (std=0.030), indiquant que la BN rend l'apprentissage plus robuste à l'initialisation. Les courbes de loss montrent une convergence plus rapide et plus propre. La BN est le vrai levier manquant pour exploiter les architectures plus complexes dans ce contexte de ré-identification.",
  },
];

// ── Build document ──
const children = [

  h1("Expériences de Modèle MLP"),
  spacer(),

  h1("Méthodologie d'évaluation des expériences MLP"),
  p("Pour les expériences menées sur les MLP, nous n'avons pas retenu l'accuracy de classification comme métrique principale. Le but final du projet est la ré-identification des jaguars : à partir d'une image requête, le modèle doit retrouver dans une galerie les images correspondant à la même identité."),
  p("Les MLP ont été entraînés comme des classifieurs d'identités (loss sparse_categorical_crossentropy) mais évalués principalement à partir de la qualité de l'embedding via des métriques de ranking. Chaque expérience est répétée sur 5 seeds différentes (42, 123, 456, 789, 1337) afin de mesurer la variance inter-run et d'évaluer la robustesse de chaque configuration."),

  h2("1. AP, mAP et IB-mAP"),
  p("Pour une image requête, on classe les images de la galerie par similarité cosinus décroissante. L'Average Precision (AP) mesure la qualité de ce classement en tenant compte de la position des bonnes correspondances. L'Identity Balanced mAP (val_ibmap) moyenne d'abord les AP par identité puis entre identités, évitant que les identités sur-représentées dominent l'évaluation."),

  h2("2. Rank@k"),
  p("rank@1, rank@5 et rank@10 indiquent si au moins une image de la bonne identité apparaît dans le top k des résultats retournés. Ces métriques permettent une lecture directe de la qualité de récupération."),

  h2("3. Métriques par identité"),
  p("identity_ap_p10 : 10e percentile des AP par identité — indicateur sur les identités les plus difficiles. identity_ap_std : écart-type des AP — mesure l'homogénéité des performances entre identités."),

  h2("Convention adoptée"),
  bullet("val_ibmap : métrique principale pour comparer les expériences ;"),
  bullet("rank@1, rank@5, rank@10 : qualité des premiers résultats retournés ;"),
  bullet("identity_ap_p10 : comportement sur les identités difficiles ;"),
  bullet("identity_ap_std : homogénéité entre identités ;"),
  bullet("loss (train / val) : stabilité et convergence de l'apprentissage."),
  spacer(),

  h1("MLP"),
];

// Add all 10 experiments
for (const exp of EXPERIMENTS) {
  children.push(h2(exp.title));
  children.push(labelPara("Architecture :", exp.arch));
  children.push(labelPara("Hypothèse :", exp.hypo));
  children.push(labelPara("Résultats (5 seeds) :", exp.metrics));
  children.push(...curves(exp.id));
  children.push(labelPara("Conclusion :", exp.conclusion));
  children.push(spacer());
}

const doc = new Document({
  styles: {
    default: { document: { run: { font: "Arial", size: 24 } } },
    paragraphStyles: [
      {
        id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 36, bold: true, font: "Arial", color: "1F3864" },
        paragraph: { spacing: { before: 320, after: 120 }, outlineLevel: 0 },
      },
      {
        id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 28, bold: true, font: "Arial", color: "2E75B6" },
        paragraph: { spacing: { before: 240, after: 80 }, outlineLevel: 1 },
      },
    ],
  },
  numbering: {
    config: [{
      reference: "bullets",
      levels: [{
        level: 0, format: LevelFormat.BULLET, text: "\u2022",
        alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 720, hanging: 360 } } },
      }],
    }],
  },
  sections: [{
    properties: {
      page: {
        size: { width: 11906, height: 16838 },
        margin: { top: 1134, right: 1134, bottom: 1134, left: 1134 },
      },
    },
    children,
  }],
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync(OUT, buf);
  console.log("Done: " + OUT + " (" + (buf.length / 1024 / 1024).toFixed(1) + " MB)");
}).catch(err => { console.error(err); process.exit(1); });
