"use strict";
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun,
  HeadingLevel, AlignmentType, LevelFormat, BorderStyle,
} = require("docx");

const GRAPHS = path.join(__dirname, "mlp_graphs");
const OUT    = path.join(__dirname, "Rapport_MLP.docx");

// A4, margins 2cm each side
// 1cm = 566.93 DXA → 2cm ≈ 1134 DXA
const MARGIN = 1134;
// Images: target width 14cm ≈ 794px @150dpi, aspect 1153/2012
const IMG_W = 794;
const IMG_H = Math.round(794 * (1153 / 2012)); // ≈ 455

function img(name) {
  const data = fs.readFileSync(path.join(GRAPHS, name));
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 120, after: 120 },
    children: [
      new ImageRun({
        type: "png",
        data,
        transformation: { width: IMG_W, height: IMG_H },
        altText: { title: name, description: name, name },
      }),
    ],
  });
}

function h1(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_1,
    spacing: { before: 300, after: 120 },
    children: [new TextRun({ text, bold: true, size: 36, font: "Arial" })],
  });
}

function h2(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_2,
    spacing: { before: 240, after: 80 },
    children: [new TextRun({ text, bold: true, size: 28, font: "Arial" })],
  });
}

function p(text) {
  return new Paragraph({
    alignment: AlignmentType.BOTH,
    spacing: { before: 80, after: 80, line: 276, lineRule: "auto" },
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
  return new Paragraph({ children: [new TextRun("")], spacing: { before: 60, after: 60 } });
}

const children = [
  // ── TITRE ──
  h1("Expériences de Modèle MLP"),
  spacer(),

  // ── MÉTHODOLOGIE ──
  h1("Méthodologie d'évaluation des expériences MLP"),
  p("Pour les expériences menées sur les MLP, nous n'avons pas retenu l'accuracy de classification comme métrique principale. Le but final du projet est la ré-identification des jaguars : à partir d'une image requête, le modèle doit retrouver dans une galerie les images correspondant à la même identité. Dans ce cadre, ce qui nous intéresse n'est pas seulement de savoir si le modèle reconnaît correctement une image isolée, mais surtout de savoir si les représentations apprises permettent de rapprocher les images d'un même jaguar et d'éloigner celles des autres identités."),
  p("Les MLP ont donc été entraînés comme des classifieurs d'identités, avec une couche de sortie produisant des logits et une loss de classification sparse_categorical_crossentropy, mais ils ont été évalués principalement à partir de la qualité de l'embedding produit par le modèle. Pour cela, les images sont comparées entre elles à l'aide d'une similarité cosinus entre embeddings, puis les résultats sont analysés avec des métriques de ranking."),

  h2("1. AP, mAP et IB-mAP"),
  p("Pour une image requête, on classe les images de la galerie par similarité décroissante. L'Average Precision, ou AP, mesure la qualité de ce classement en tenant compte de la position des bonnes correspondances dans la liste. Plus les images de la bonne identité apparaissent tôt, plus l'AP est élevée."),
  p("La mAP, pour Mean Average Precision, correspond ensuite à la moyenne des AP calculées sur plusieurs requêtes. C'est une métrique plus adaptée que l'accuracy lorsqu'on cherche à évaluer la qualité d'un classement, et pas seulement une prédiction de classe."),
  p("Dans nos expériences MLP, la métrique principale utilisée est l'Identity Balanced mAP, notée val_ibmap dans les logs. Son principe est de calculer les AP, de les moyenner d'abord au niveau de chaque identité, puis de faire la moyenne entre les identités. Cela évite que les identités qui possèdent beaucoup d'images pèsent trop fortement dans l'évaluation. Cette métrique donne donc une vision plus équilibrée de la qualité de ré-identification."),

  h2("2. Rank@k"),
  p("Nous suivons aussi les métriques rank1, rank5 et rank10. Elles indiquent si au moins une image de la bonne identité apparaît parmi les premiers résultats retournés par le modèle. rank1 signifie que la bonne identité apparaît en première position. rank5 signifie qu'elle apparaît dans les cinq premières positions. rank10 signifie qu'elle apparaît dans les dix premières positions."),

  h2("3. Métriques par identité"),
  p("Afin de ne pas regarder uniquement la performance moyenne, nous suivons aussi des métriques calculées à partir des AP par identité. La métrique identity_ap_p10 correspond au 10e percentile des scores AP par identité — elle donne une indication sur les identités les plus difficiles. La métrique identity_ap_std correspond à l'écart-type des AP par identité et mesure la dispersion des performances entre les identités."),

  h2("4. Loss de classification et métriques de ré-identification"),
  p("Même si les modèles MLP sont évalués principalement avec des métriques de ré-identification, l'entraînement repose sur une loss de classification. La loss permet de vérifier si l'apprentissage se déroule correctement et si le modèle converge. Cependant, une baisse de la loss ne garantit pas forcément une amélioration de la ré-identification. C'est pour cela que la loss est utilisée comme indicateur de stabilité et de convergence, mais pas comme métrique principale pour choisir le meilleur modèle."),

  h2("Convention adoptée dans la partie MLP"),
  bullet("loss désigne la loss de classification ;"),
  bullet("train_loss et val_loss permettent de suivre la stabilité de l'apprentissage et les signes éventuels de sur-apprentissage ;"),
  bullet("val_ibmap est la métrique principale utilisée pour comparer les expériences de ré-identification ;"),
  bullet("rank1, rank5 et rank10 permettent d'analyser la qualité des premiers résultats retournés par le modèle ;"),
  bullet("identity_ap_p10 permet d'observer le comportement du modèle sur les identités les plus difficiles ;"),
  bullet("identity_ap_std permet d'observer l'homogénéité des performances entre identités."),
  spacer(),

  // ── EXPÉRIENCES ──
  h1("MLP"),

  // E00
  h2("E00 – Baseline : [512] ReLU, Adam lr=1e-3, emb=64"),
  p("La première configuration testée est volontairement simple et sert de point de départ. L'idée est de pouvoir itérer progressivement et de trouver, à travers les expériences suivantes, la configuration la plus simple capable de bien fonctionner, afin d'éviter d'utiliser trop tôt un modèle trop complexe qui sur-apprendrait. Partir d'une configuration simple permet aussi de mieux comprendre l'impact de chaque paramètre ou choix architectural avant de passer, avec plus de confiance, à des configurations plus coûteuses à entraîner et à ajuster."),
  p("Pour cette première configuration, nous avons un MLP composé d'une seule couche cachée de 512 neurones avec activation ReLU, suivie d'une couche d'embedding de dimension 64, puis d'une couche de classification. L'optimiseur utilisé est Adam avec un learning rate de 1e-3. Aucune régularisation n'est appliquée. L'entraînement est piloté par un early stopping surveillant val_ibmap plutôt que la seule loss de classification."),
  img("E00.png"),
  p("Cette première expérience établit un score de référence de val_ibmap = 0.3795. On observe que le modèle converge de manière relativement stable et atteint un niveau de performance raisonnable pour une architecture aussi minimale. La loss de classification diminue progressivement et l'IB-mAP s'améliore sur les premières époques avant de se stabiliser. Ce résultat servira de référence pour mesurer l'impact de chaque modification dans les expériences suivantes."),
  spacer(),

  // E01
  h2("E01 – Activation Tanh : remplacement de ReLU par Tanh"),
  p("Après E00, une question naturelle est de savoir si le choix de la fonction d'activation a un impact significatif sur la qualité de ré-identification. Pour isoler cet effet, on conserve exactement la même architecture que E00 et on remplace uniquement ReLU par Tanh."),
  img("E01.png"),
  p("Les résultats sont très nets : val_ibmap = 0.1732, soit une dégradation massive par rapport à E00 (0.3795). Tanh produit des performances nettement inférieures à ReLU sur cette architecture. Cela s'explique par le phénomène de saturation de Tanh : pour des valeurs d'entrée éloignées de zéro, le gradient devient très petit, ce qui ralentit ou bloque l'apprentissage. ReLU évite ce problème en conservant un gradient constant pour les activations positives. La conclusion est claire : on conserve ReLU pour toutes les expériences suivantes."),
  spacer(),

  // E02
  h2("E02 – Learning rate élevé : Adam lr=1e-2"),
  p("Après avoir confirmé que ReLU est l'activation de référence, une autre question naturelle concerne le learning rate. Dans E00, on utilise lr=1e-3 qui est la valeur par défaut d'Adam. On teste ici un learning rate dix fois plus élevé (lr=1e-2) pour voir si une optimisation plus agressive permet d'améliorer la convergence."),
  img("E02.png"),
  p("Le résultat est décevant : val_ibmap = 0.1981, nettement en dessous de E00 (0.3795). Un learning rate trop élevé rend l'optimisation instable : le modèle oscille autour des minima sans converger proprement, et l'early stopping s'active rapidement. Cela confirme que lr=1e-3 est un meilleur point de départ pour Adam sur cette architecture."),
  spacer(),

  // E03
  h2("E03 – Learning rate faible : Adam lr=1e-4"),
  p("Puisque lr=1e-2 est trop élevé, on teste l'extrême opposé avec lr=1e-4. L'hypothèse est qu'un learning rate plus faible pourrait produire une convergence plus lisse et éventuellement atteindre un meilleur optimum, au prix d'une convergence plus lente. On augmente la patience de l'early stopping à 20 époques pour laisser au modèle plus de temps pour converger."),
  img("E03.png"),
  p("Le résultat est val_ibmap = 0.3026, légèrement inférieur à E00 (0.3795). La convergence est plus lente mais plus stable. Cependant, avec seulement 100 époques et ce learning rate très faible, le modèle n'a peut-être pas encore atteint son optimum. À ce stade, lr=1e-3 reste le meilleur choix parmi les trois valeurs testées. On conserve donc lr=1e-3 comme référence pour la suite."),
  spacer(),

  // E04
  h2("E04 – SGD avec momentum : comparaison d'optimiseurs"),
  p("Les expériences sur les CNN ont montré que SGD avec momentum pouvait être un optimiseur très efficace. On teste ici cette même configuration sur le MLP, avec SGD lr=1e-2 et momentum=0.9, pour comparer directement avec Adam."),
  img("E04.png"),
  p("Le résultat est val_ibmap = 0.2997, inférieur à E00 avec Adam (0.3795). Contrairement aux CNN où SGD avec momentum apportait un gain significatif, pour le MLP Adam reste clairement supérieur. Cela s'explique par le fait qu'Adam adapte le learning rate de manière individuelle pour chaque paramètre, ce qui est particulièrement utile pour les architectures denses où les gradients peuvent varier fortement d'une couche à l'autre. On confirme donc Adam comme optimiseur de référence pour toutes les expériences MLP suivantes."),
  spacer(),

  // E05
  h2("E05 – Dimension d'embedding : emb=128"),
  p("Après avoir fixé les hyperparamètres d'optimisation (ReLU, Adam lr=1e-3), on s'intéresse maintenant à l'architecture elle-même. La dimension de l'embedding est le paramètre le plus directement lié à la qualité de la ré-identification : c'est dans cet espace que les similarités cosinus sont calculées. On double la dimension de 64 à 128 pour voir si plus de capacité de représentation améliore le ranking."),
  img("E05.png"),
  p("On observe une amélioration significative : val_ibmap = 0.4526, soit +0.073 par rapport à E00 (0.3795). Doubler la dimension de l'embedding permet au modèle de mieux séparer les identités dans l'espace de représentation. Avec 128 dimensions, les vecteurs d'embedding peuvent encoder des motifs plus fins et plus discriminants. C'est la meilleure configuration observée jusqu'ici. La dimension d'embedding est clairement un levier important pour la ré-identification."),
  spacer(),

  // E06
  h2("E06 – Profondeur : architecture [512, 256]"),
  p("Après avoir identifié l'embedding comme levier clé, on s'intéresse à la profondeur du réseau. On ajoute une deuxième couche cachée (256 neurones) tout en conservant emb=64 de E00, pour isoler l'effet de la profondeur indépendamment de la dimension d'embedding."),
  img("E06.png"),
  p("Le résultat est val_ibmap = 0.3676, légèrement inférieur à E00 (0.3795) avec la même emb=64. Ajouter une couche cachée sans augmenter la dimension d'embedding ne suffit pas à améliorer les performances. La profondeur supplémentaire peut même nuire légèrement si l'embedding reste trop petit pour tirer parti des features plus abstraites apprises par les couches supplémentaires. Cette expérience montre que la dimension d'embedding est plus déterminante que la profondeur du réseau pour la ré-identification."),
  spacer(),

  // E07
  h2("E07 – Profondeur + grande dimension : [512, 256] + emb=128"),
  p("E05 a montré que emb=128 apporte un gain important (+0.073). E06 a montré que la profondeur seule sans augmenter l'embedding ne suffit pas. On teste maintenant la combinaison des deux : architecture [512, 256] avec emb=128, pour voir si ces deux améliorations se combinent de manière positive."),
  img("E07.png"),
  p("Le résultat est surprenant : val_ibmap = 0.3537, nettement inférieur à E05 (0.4526) qui utilise une seule couche cachée avec emb=128. Combiner profondeur et grande dimension d'embedding s'avère contre-productif dans ce cas. Une explication possible est que l'ajout d'une couche intermédiaire introduit plus de complexité dans l'optimisation, et que sans régularisation adaptée, le modèle a du mal à converger vers un bon optimum. Cette expérience illustre que l'augmentation de la complexité architecturale n'est pas toujours bénéfique."),
  spacer(),

  // E08
  h2("E08 – Régularisation par Dropout : dropout=0.3 sur architecture E07"),
  p("E07 a suggéré que la combinaison profondeur + grande dimension pouvait être difficile à optimiser. Une hypothèse est que le modèle sur-apprend. On teste donc l'ajout d'un dropout de 0.3 après chaque couche cachée, en conservant l'architecture [512, 256] avec emb=128."),
  img("E08.png"),
  p("Le résultat est encore plus mauvais : val_ibmap = 0.2529. Le dropout aggrave les performances sur cette configuration. Cela s'explique par le fait qu'un dropout de 0.3 masque aléatoirement 30% des neurones à chaque itération, ce qui rend l'apprentissage des représentations difficile, surtout lorsque le modèle n'est pas encore en régime de sur-apprentissage avéré. Le dropout n'est pas le bon outil ici. La conclusion la plus raisonnable est que le problème de E07 ne vient pas du sur-apprentissage mais d'un problème d'optimisation ou de stabilité de l'apprentissage. Cela motive le test de la Batch Normalization."),
  spacer(),

  // E09
  h2("E09 – Batch Normalization : architecture E07 + BN"),
  p("Après E07 et E08, on a vu que la combinaison profondeur + grande dimension produit de moins bonnes performances qu'attendu, et que le dropout ne résout pas le problème. Une autre piste est la Batch Normalization (BN). La BN normalise les activations de chaque couche par mini-batch, ce qui stabilise les distributions internes et facilite l'apprentissage dans les architectures plus profondes. On reprend donc l'architecture [512, 256] avec emb=128 et on ajoute la BN avant chaque activation."),
  img("E09.png"),
  p("Cette fois, le résultat est excellent : val_ibmap = 0.5152, soit le meilleur score de toutes les expériences MLP. La BN permet au modèle de tirer pleinement parti de la combinaison profondeur + grande dimension d'embedding. En stabilisant les activations entre les couches, elle facilite la propagation du gradient et permet une convergence plus efficace vers un meilleur optimum. La BN s'avère donc être le vrai levier manquant pour faire fonctionner cette architecture plus complexe."),
  p("Avec le recul, on peut tracer une ligne directrice claire à travers les expériences MLP : ReLU est indispensable (E01), Adam est l'optimiseur de référence (E04), la dimension d'embedding est le levier architectural le plus important (E05), et la Batch Normalization est ce qui permet de faire fonctionner les architectures plus profondes avec de grandes dimensions d'embedding (E09). Le résultat final de 0.515 d'IB-mAP représente une amélioration de +0.136 par rapport au baseline E00, obtenue de manière progressive et motivée à chaque étape."),
];

const doc = new Document({
  styles: {
    default: {
      document: { run: { font: "Arial", size: 24 } },
    },
    paragraphStyles: [
      {
        id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 36, bold: true, font: "Arial", color: "1F3864" },
        paragraph: { spacing: { before: 300, after: 120 }, outlineLevel: 0 },
      },
      {
        id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 28, bold: true, font: "Arial", color: "2E75B6" },
        paragraph: { spacing: { before: 200, after: 80 }, outlineLevel: 1 },
      },
    ],
  },
  numbering: {
    config: [
      {
        reference: "bullets",
        levels: [{
          level: 0, format: LevelFormat.BULLET, text: "\u2022",
          alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 720, hanging: 360 } } },
        }],
      },
    ],
  },
  sections: [{
    properties: {
      page: {
        size: { width: 11906, height: 16838 },
        margin: { top: MARGIN, right: MARGIN, bottom: MARGIN, left: MARGIN },
      },
    },
    children,
  }],
});

Packer.toBuffer(doc).then((buffer) => {
  fs.writeFileSync(OUT, buffer);
  console.log("Done: " + OUT);
}).catch((err) => {
  console.error("Error:", err);
  process.exit(1);
});
