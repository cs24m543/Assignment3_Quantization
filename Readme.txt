To produce the train results-
1. Ensure all files are available:
1.1 model.py
1.2 test.py
1.3 train.py
1.4 quant_aware_finetune.py

2. Ensure the best baseline model is available i.e. final_pruned.pth

3. Run the following command to train-
python quant_aware_finetune.py --pruned-checkpoint .\prune_runs_structured\final_pruned.pth --data .\data --batch-size 64 --qat-epochs 8 --lr 0.0005 --num-workers 0 --save-dir .\prune_runs_structured

4. The best model after Quantization is : final_pruned_int8_full.pth
