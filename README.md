# CADSRec: Causal Adversarial Decision-Space Alignment for Sequential Recommendation

CADSRec：基于决策空间对抗对齐的因果序列推荐方法

面向序列推荐的因果干预响应预测方法，结合观测表征适配器（ObsAdapter）与决策空间对抗对齐（DSAA）。

## 安装

```bash
conda env create -f CADSRec_env.yaml
conda activate cadsrec
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install numpy scipy scikit-learn tqdm
```

## 数据

| 数据集 | 获取方式 |
| --- | --- |
| GPT4-books | 已包含于 `src/data/`。 |
| Amazon-Electronics-SemiSyn | `python src/build_amazon_semisynthetic.py --input data/amazon/Electronics_5.json.gz --output src/data/Amazon-Electronics-SemiSyn` |
| KuaiRand-Pure | 从 [Zenodo](https://zenodo.org/records/10439422) 下载后运行 `python src/preprocess_kuairand_pure.py`（参数见脚本）。 |

## 使用

所有命令在 `src/` 下运行。第一阶段预训练 backbone，第二阶段训练 CADSRec；去掉 `--use_cadsrec`
即训练 CSRec 基线。

### GPT4-books（lr 5e-4，β=0.01）

```bash
cd src
python run_rec.py --model_type BERT4Rec --data_dir ./data \
  --obs_data_name observations/books_1207_temp_0.7 \
  --rec_data_name interventions/books_1207_temp_0.7 \
  --dec_data_name interventions/decisions_1207_temp_0.7 \
  --lr 0.0005 --num_attention_heads 2 --train_name books_bert4rec_s42 --epochs 200

python main.py --model_type BERT4Rec --data_dir ./data \
  --obs_data_name observations/books_1207_temp_0.7 \
  --rec_data_name interventions/books_1207_temp_0.7 \
  --dec_data_name interventions/decisions_1207_temp_0.7 \
  --lr 0.0005 --num_attention_heads 2 \
  --load_pretrain_model books_bert4rec_s42 --train_name books_cadsrec_s42 --epochs 200 \
  --use_cadsrec --warmup_epochs 0 --beta_gen 0.01
```

### Amazon-Electronics-SemiSyn（lr 5e-4，β=0.001）

```bash
cd src
python run_rec.py --model_type BERT4Rec --data_dir ./data/Amazon-Electronics-SemiSyn \
  --obs_data_name observations/amazon_electronics_semisyn_obs \
  --lr 0.0005 --num_attention_heads 2 --train_name amazon_bert4rec_s42 --epochs 200

python main.py --model_type BERT4Rec --dataset_format amazon_semisyn_event \
  --semisyn_dir ./data/Amazon-Electronics-SemiSyn \
  --lr 0.0005 --num_attention_heads 2 \
  --load_pretrain_model amazon_bert4rec_s42 --train_name amazon_cadsrec_s42 --epochs 200 \
  --use_cadsrec --warmup_epochs 0 --beta_gen 0.001
```

### KuaiRand-Pure（lr 0.001，β=0.01）

```bash
cd src
python run_rec.py --model_type BERT4Rec --data_dir ./data/KuaiRand-Pure \
  --obs_data_name obs_frozen \
  --lr 0.001 --num_attention_heads 2 --train_name kr_bert4rec_s42 --epochs 200

python main.py --model_type BERT4Rec --dataset_format kuairand_event \
  --kuairand_dir ./data/KuaiRand-Pure \
  --lr 0.001 --num_attention_heads 2 \
  --load_pretrain_model kr_bert4rec_s42 --train_name kr_cadsrec_s42 --epochs 200 \
  --use_cadsrec --warmup_epochs 0 --beta_gen 0.01
```

## 基线

GRU4Rec、Caser、SASRec、BERT4Rec、FMLPRec、BSARec、MUFFIN、BlossomRec、IERec、CaseRec、CSRec。
