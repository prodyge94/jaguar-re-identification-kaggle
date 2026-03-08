Pour synchroniser les logs locaux avec logs distants sur kaggle : 
```
conda run -n ML_BASE_ESGI ./sync_tb_logs_with_kaggle.sh revver/jaguar-tb-logs-mlp mlp
conda run -n ML_BASE_ESGI ./sync_tb_logs_with_kaggle.sh revver/jaguar-tb-logs-cnn cnn

```
A remplacer revver par votre nom d'utilisateur kaggle et mlp/cnn par le nom de votre dossier de logs locaux utilisé par rapport au dossier kaggle_tb_logs

Ensuite, exemple pour visualiser les logs tensorboard de kaggle pour cnn: 
```
conda run -n ML_BASE_ESGI tensorboard --logdir kaggle_tb_logs/cnn
```