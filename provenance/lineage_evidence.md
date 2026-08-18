# Final-model lineage evidence

The retained historical launcher
`jobs/legacy/submit_raven_f2_nfg64_nfd64_dw1e-1_lpw2.0_l1w0.0_lrgtod0.5_3dlpips_AEv5_gan_finetune.sh`
passes:

```text
--resume logs/2025-06-17T15-07-23_raven_f2_nfg64_nfd64_dw1e-1_lpw2.0_l1w0.0_lrgtod0.5_3dlpips_AEv5_test_afterwarmup/checkpoints/last.ckpt
```

Slurm job `44992785` then printed:

```text
Restored 3D checkpoint from logs/2025-06-17T15-07-23_raven_f2_nfg64_nfd64_dw1e-1_lpw2.0_l1w0.0_lrgtod0.5_3dlpips_AEv5_test_afterwarmup/checkpoints/last.ckpt
```

The same job ended at `2025-06-25T05:29:49` due to its scheduler time
limit. The large raw Slurm files are deliberately outside this bundle; these
lines were extracted during the read-only experiment audit.
