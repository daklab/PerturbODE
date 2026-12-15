# PerturbODE (ICML 2026)

PerturbODE is an interpretable Neural ODE framework for joint genetic perturbation prediction and gene regulatory network discovery from single-cell perturbational data. You can refer to our [preprint](https://arxiv.org/abs/2501.02409) or [ICML 2026 poster](https://icml.cc/virtual/2026/poster/61747) for more details.

![PerturbODE main figure](/perturbode.png)

## Code Availability

This repository contains the code for reproducing the TF Atlas experiments. Code for experiments on simulated data will be made available soon.

## Repository Structure

- [`src_original/`](./src_original/) — A cleaned-up version of the original implementation.
- [`src_perturbode_tools/`](./src_perturbode_tools/) — A refactored version of the original implementation.

## Processed Data 

Processed TF Atlas data can be found under: https://drive.google.com/drive/folders/17nlkugL064fp2XpPeLwtHLIuRwZu2Uvi?usp=drive_link

## Contact

- [Zaikang Lin](https://zaikanglin.com/): [zl3135@columbia.edu](mailto:zl3135@columbia.edu)  or [zaikang.lin@helmholtz-munich.de](mailto:zaikang.lin@helmholtz-munich.de)
- [Sei Chang](https://seichang.me/): [shc2170@columbia.edu](mailto:shc2170@columbia.edu)
- [Aaron Zweig](https://aaronzweig.github.io/): [az2888@columbia.edu](mailto:az2888@columbia.edu)
- [David A. Knowles](https://daklab.github.io/): [dak2173@columbia.edu](mailto:dak2173@columbia.edu)

## Citation

If you use PerturbODE in your research, please cite:

```bibtex
@article{perturbode2026,
  title   = {Interpretable Neural ODEs for Gene Regulatory Network Discovery under Perturbations},
  author  = {Lin, Zaikang and Chang, Sei and Zweig, Aaron and Kang, Minseo and Theis, Fabian J. and Azizi, Elham and Knowles, David A.},
  journal = {arXiv preprint arXiv:2501.02409},
  year    = {2025}
}
```
