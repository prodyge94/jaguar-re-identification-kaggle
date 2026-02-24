# Jaguar Re-ID - Workflow Notebooks Kaggle

## 1) Prerequis Kaggle

Avant de lancer les notebooks sur Kaggle:

1. Importer le notebook
2. Vérifier:
   - `Accelerator`: GPU (ex: `GPU T4 x2`)
   - `Internet`: ON
   - `Persistence`: activer un mode qui conserve **fichiers + variables** (pas seulement `Variables only`)
3. Ajouter les secrets Kaggle dans `Add-ons -> Secrets`:
   - `KAGGLE_USERNAME`
   - `KAGGLE_KEY`
   Il s'agit de la clé API à configurer une fois dans les settings du compte.

Le code gère ensuite automatiquement:

- `KAGGLE_KEY`
- `KAGGLE_API_TOKEN` (copie depuis `KAGGLE_KEY` si necessaire)

## 2) Prerequis Local

En local, le code peut lire les credentials depuis:

1. variables d'environnement (`KAGGLE_USERNAME`, `KAGGLE_KEY` ou `KAGGLE_API_TOKEN`)
2. puis `~/.kaggle/kaggle.json`

Dataset et chemins sont definis via `PathsConfig` dans chaque notebook.


- la version actuelle des notebooks est configurée pour des chemins competition:
  - `/kaggle/input/competitions/jaguar-re-id/...`
- les chemins peuvent être adaptés via `PathsConfig` (train) et `SubmitConfig` (submit).

## 3) Notebook Train - `train-*.ipynb`

## 3.1 Cellule de config (point principal)

Dans `BASE_CONFIG` + `EXPERIMENTS`, plusieurs paramètres sont cnfigurables:

- hyperparametres entrainement
- preprocess
- cache preprocess
- debug preprocess
- logique champion
- options d'arret/reprise de suite de runs

Variables globales importantes:

- `STOP_ON_ERROR`
- `SKIP_COMPLETED`
- `UPLOAD_TO_KAGGLE`
- `PRIMARY_METRIC`
- `HIGHER_IS_BETTER`

Signification :

- `STOP_ON_ERROR`: si `True`, la suite de training runs s'arrête au premier run en echec (`failed`) ou au premier cas `trained_upload_failed`. Si `False`, le notebook continue les runs suivants.
- `SKIP_COMPLETED`: si `True`, le notebook lit `runs_summary.csv` et saute les `run_id` deja marqués `status=done`. La clé de décision est le `run_id` (pas la comparaison des hyperparamètres).
- `UPLOAD_TO_KAGGLE`: si `True`, le notebook publie chaque run via `kagglehub.model_upload`. Si `False`, il n'upload rien et garde seulement les artefacts locaux.
- `PRIMARY_METRIC`: nom de la métrique de référence (ex: `val_acc`, `val_loss`). Elle sert a:
  - trier le resumé final des runs
  - décider les promotions champion
- `HIGHER_IS_BETTER`: direction d'optimisation de `PRIMARY_METRIC`.
  - `True`: une valeur plus grande est meilleure (cas typique `val_acc`)
  - `False`: une valeur plus petite est meilleure (cas typique `val_loss`)

Important:

- `PRIMARY_METRIC` doit correspondre a une colonne metrique num"rique éffectivement présente dans les rows de run.
- si `PRIMARY_METRIC` / `HIGHER_IS_BETTER` sont mal configurés, la séléction du champion sera fausse.

Fichiers de suivi produits:

- `RUNS_SUMMARY_PATH` -> `runs_summary.csv`
- `CHAMPION_GLOBAL_PATH` -> `champion_global.json`
- `CHAMPIONS_BY_FAMILY_PATH` -> `champions_by_family.json`
- `CHAMPION_HISTORY_PATH` -> `champion_history.csv`

Objectif et format des fichiers:

- `runs_summary.csv`:
  - objectif: journal principal de campagne (reprise, audit, comparaison runs)
  - format: CSV, 1 ligne par run
  - colonnes utiles: `run_id`, `status`, `uploaded`, métriques (`val_acc`, `val_loss`), `handle`, `model_dir`, infos cache/champion, `error`, `traceback`
  - statuts typiques: `done`, `failed`, `trained_upload_failed`

- `champion_global.json`:
  - objectif: source de verité du meilleur modele global courant
  - format: JSON objet unique (ex: `run_id`, `handle`, `model_family`, `metric_name`, valeur métrique, timestamps, `alias_handle` si publié)

- `champions_by_family.json`:
  - objectif: meilleurs modèles par famille (`linear`, `cnn`, etc.)
  - format: JSON dictionnaire `{family -> champion_record}`

- `champion_history.csv`:
  - objectif: historique append-only des promotions champion
  - format: CSV, 1 ligne par changement de champion
  - colonnes utiles: `scope`, `reason`, `old_*`, `new_*`, metrique, `alias_handle`, `timestamp_utc`

## 3.2 Preprocess

Bloc `BASE_CONFIG["preprocess"]`:

- `image_size`: taille cible
- `resize_mode`: template actuel attend `resize_with_pad`
- `normalize_mode`: template actuel attend `zero_one`
- `augmentation_enabled`: data augmentation pour l'entraînement
- `use_preprocessed_cache`: active le cache preprocess pour les images redimensionnées pour ne pas refaire le redimensionnement à chaque lancement. (Nécessite la persistance des files sur kaggle pour en bénéficier d'une session à une autre)
- `interpolation`: interpolation resize

Note:

- `use_preprocessed_cache=True` n'est pas compatible avec `augmentation_enabled=True` dans ce template.

## 3.3 Cache preprocess

Quand `use_preprocessed_cache=True`:

- les images preprocessees sont stockées dans `/kaggle/working/preprocessed_cache/...`
- les runs suivants réutilisent ce cache si signature preprocess identique

Bloc `BASE_CONFIG["cache"]`:

- `clear_preprocessed_cache_at_end`
- `clear_preprocessed_cache_scope` (`used_only` ou `all`)

Note Kaggle:

-  Pour réutiliser le cache entre sessions persistantes: mettre `clear_preprocessed_cache_at_end=False`

## 3.4 Debug preprocess

Bloc `BASE_CONFIG["debug_preprocess"]`:

- `enabled`
- `num_images`
- `fail_on_issue`

Si active:

- sauvegarde d'exemples originaux + preprocesses dans `/kaggle/working/preprocess_debug/...`

## 3.5 Champion (global + par famille)

Bloc `BASE_CONFIG["champion"]`:

- `enabled`
- `scope`: `global`, `by_family`, `global_and_family`
- `require_uploaded`: ne considère que runs uploadés
- `publish_kaggle_alias`: publie un alias Kaggle champion
- `global_alias_slug`: alias global (ex: `champion`)
- `family_alias_prefix`: prefix alias famille (ex: `champion-`)
- `model_complexity_rank`: si égalite metrique, détermine quel modèle est retenu

Comportement:

1. à la fin de chaque run `done`, le notebook compare au champion courant
2. promotion uniquement si strictement meilleur selon:
   - `PRIMARY_METRIC`
   - `HIGHER_IS_BETTER`
3. en cas d'égalite metrique: famille la plus simple selon `model_complexity_rank`
4. écriture/mise à jour:
   - `champion_global.json`
   - `champions_by_family.json`
   - `champion_history.csv`
5. si `publish_kaggle_alias=True`, publie aussi:
   - alias global: `.../champion`
   - alias famille: `.../champion-<family>`

Attention:

- `publish_kaggle_alias=True` déclenche un upload additionnel lors d'une promotion champion.
- en mode `fail hard`, un échec sur cet upload fait echouer le run.

## 3.6 Resumé des expérimentations

`runs_summary.csv` contient notamment:

- run_id, status, uploaded
- metriques (`val_acc`, `val_loss`)
- handle Kaggle
- infos cache
- infos champion (`champion_updated`, `champion_scope`)
- error / traceback si échec

## 4) Notebook Submit - `submit-*.ipynb`

## 4.1 Choix de la source modele

Dans `SubmitConfig`:

- `model_source = "kaggle"` ou `model_source = "local"`
- si `kaggle`: utiliser `kaggle_model_handle`
- si `local`: utiliser `local_model_path`

Par defaut, le handle pointe vers l'alias champion:

- `revver/jaguar-re-id-reid-<model_type>/keras/champion où <model_type> peut être linear, mlp, etc`

## 4.2 Validation stricte metadata

Le notebook submit est strict:

- `schema_version` doit etre `v1`
- `embedding_layer_name` obligatoire
- `preprocess` obligatoire avec cles attendues
- `resize_mode` attendu: `resize_with_pad`
- `normalize_mode` attendu: `zero_one`

Si metadata invalide: erreur explicite (fail fast).

## 4.3 Génération de la soumission

Le notebook:

1. charge modele + metadata
2. réconstruit le modele d'embedding depuis `embedding_layer_name`
3. calcule embeddings test
4. calcule similarite cosinus
5. clip score dans `[0, 1]`
6. ecrit `my_submission.csv`

## 4.4 Soumission automatique optionnelle

Cellule finale:

- `AUTO_SUBMIT = False` par defaut
- si `True`, appelle `api.competition_submit(...)`
- `MESSAGE` sert de commentaire de soumission (historique Kaggle)

## 5) Procédure équipe récommandee

1. Lancer `train_*.ipynb` sur Kaggle.
2. Verifier que le run finit en `status=done` et `uploaded=True`.
3. Verifier la creation/maj:
   - `champion_global.json`
   - `champions_by_family.json`
   - `champion_history.csv`
4. Lancer `submit_*.ipynb` avec:
   - `model_source="kaggle"`
   - `kaggle_model_handle` sur alias `champion` (ou handle specifique)
5. Générer `my_submission.csv`.
6. Activer `AUTO_SUBMIT=True` seulement quand vous etes prets.

## 6) Problèmes fréquents

`401/403` sur upload Kaggle:

- secrets manquants ou invalides
- internet OFF

Pas de fichier champion:

- run skipped (`SKIP_COMPLETED=True`)
- run pas `done`
- upload non reussi alors que `require_uploaded=True`

