# DWS's surface predictor, nemotron14_b200 (m8/dws2/dws_surface.py)

614 calibration traces, surface 65 blocks x 32 steps, MiniLM-L12, 32 threads.

- all stage A, heads on the frozen encoder: 36 epochs, validation 192.1671
- all stage A, with the encoder: 20 epochs, validation 139.0437
- all stage B, heads on the frozen encoder: 43 epochs, validation 0.0626
- all stage B, with the encoder: 4 epochs, validation 0.0613
- fold 0 stage A, heads on the frozen encoder: 55 epochs, validation 255.2946
- fold 0 stage A, with the encoder: 20 epochs, validation 230.0831
- fold 0 stage B, heads on the frozen encoder: 31 epochs, validation 0.0920
- fold 0 stage B, with the encoder: 4 epochs, validation 0.0912
- fold 1 stage A, heads on the frozen encoder: 74 epochs, validation 187.6028
- fold 1 stage A, with the encoder: 20 epochs, validation 187.6028
- fold 1 stage B, heads on the frozen encoder: 51 epochs, validation 0.0854
- fold 1 stage B, with the encoder: 4 epochs, validation 0.0853

Calibration traces, each predicted by the model of the other half (614): Kendall tau of the cost 0.461, median relative error 0.554.

The pools, against OT1's measured steps (8000 prompts): Kendall tau of the predicted cost against the measured cost 0.544, against the measured total steps 0.544; of the predicted total steps against the measured 0.543; total-step MAE 150.3 (measured mean 338.6).
