"""Verificação biométrica 1:1 de impressão digital com CNN (EfficientNet-B0 + ArcFace).

Módulos (implementados conforme specs/):
    data           -> leitura dos datasets FVC e dos CSVs de protocolo   (spec 01)
    quality        -> controle de qualidade / FTA                         (spec 02)
    preprocessing  -> ROI, cinza, normalização, redimensionamento         (spec 02)
    model          -> backbone + cabeça de embedding                      (spec 03)
    losses         -> ArcFace                                             (spec 03)
    matching       -> similaridade de cosseno                             (spec 04)
    metrics        -> FMR, FNMR, EER, ROC/AUC, TAR@FAR                    (spec 05)
    perturbations  -> blur e rotação para robustez                        (spec 07)
    utils          -> config, seeds, logging, hardware                    (todos)
"""
