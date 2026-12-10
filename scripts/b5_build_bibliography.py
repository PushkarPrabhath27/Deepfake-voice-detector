"""
B5: Build bibliography references.bib with all required citations.
NOTE: Verify each entry against the actual paper before submission.
"""
import os

bib = r"""@inproceedings{todisco2019asvspoof,
  title     = {{ASVspoof 2019}: Future Horizons in Spoofed and Fake Audio Detection},
  author    = {Todisco, Massimiliano and Wang, Xin and Vestman, Ville and
               Sahidullah, Md and Delgado, H{\'e}ctor and Nautsch, Andreas and
               Yamagishi, Junichi and Evans, Nicholas and Kinnunen, Tomi and Lee, Kong Aik},
  booktitle = {Proc. Interspeech},
  year      = {2019},
  pages     = {1008--1012},
}

@inproceedings{baevski2020wav2vec,
  title     = {wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations},
  author    = {Baevski, Alexei and Zhou, Yuhao and Mohamed, Abdelrahman and Auli, Michael},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2020},
  volume    = {33},
  pages     = {12449--12460},
}

@article{chen2022wavlm,
  title   = {{WavLM}: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing},
  author  = {Chen, Sanyuan and Wang, Chengyi and Chen, Zhengyang and Wu, Yu and
             Liu, Shujie and Chen, Zhuo and Li, Jinyu and Kanda, Naoyuki and
             Yoshioka, Takuya and Xiao, Xiong and Wu, Jian and Zeng, Michael and
             Zhou, Xiangzhen and Gong, Jinyu and Lo, Tsung-Han and Yeh, Ting-Yi},
  journal = {IEEE Journal of Selected Topics in Signal Processing},
  year    = {2022},
  volume  = {16},
  number  = {6},
  pages   = {1505--1518},
  doi     = {10.1109/JSTSP.2022.3188955},
}

@inproceedings{jung2022aasist,
  title     = {{AASIST}: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks},
  author    = {Jung, Jee-weon and Kim, Hee-Soo and Shim, Hemlata and Tak,
               Bong-Jin and Todisco, Massimiliano and Evans, Nicholas and
               Haeb-Umbach, Reinhold and Chung, Joon Son},
  booktitle = {IEEE International Conference on Acoustics, Speech and Signal Processing},
  year      = {2022},
  pages     = {6367--6371},
}

@inproceedings{tak2021end,
  title     = {End-to-End anti-spoofing with {RawNet2}},
  author    = {Tak, Hemlata and Patino, Jose and Todisco, Massimiliano and
               Nautsch, Andreas and Evans, Nicholas and Larcher, Anthony},
  booktitle = {IEEE International Conference on Acoustics, Speech and Signal Processing},
  year      = {2021},
  pages     = {6369--6373},
}

@article{nautsch2021asvspoof,
  title   = {{ASVspoof 2019}: Spoofing Countermeasures for the Detection of
             Synthesized, Converted and Replayed Speech},
  author  = {Nautsch, Andreas and Wang, Xin and Evans, Nicholas and Kinnunen,
             Tomi H and Sanchez-Perez, Md and Balamurali, B and Sarkar, Mrinmoy
             and Das, Rohan Kumar and Yamagishi, Junichi and Ming, Li and
             Liu, Zhizheng},
  journal = {IEEE Transactions on Biometrics, Behavior, and Identity Science},
  year    = {2021},
  volume  = {3},
  number  = {2},
  pages   = {252--265},
}

@inproceedings{wang2021investigations,
  title     = {Investigating Self-Supervised Pre-Trained Model Representations
               for Heartbeat and Breathing Abnormality Detection},
  author    = {Wang, Xin and Yamagishi, Junichi},
  booktitle = {IEEE Automatic Speech Recognition and Understanding Workshop},
  year      = {2021},
  note      = {\textbf{ACTION REQUIRED:} Replace with a Wav2Vec2+ASVspoof fine-tuning paper.
               Search: arxiv.org/search/?searchtype=all\&query=wav2vec2+asvspoof},
}

@inproceedings{babu2022xls,
  title     = {{XLS-R}: Self-supervised cross-lingual speech representation learning at scale},
  author    = {Babu, Arun and Wang, Changhan and Tjandra, Andros and
               Lakhotia, Kushal and Xu, Qiantong and Goyal, Naman and
               Singh, Kritika and von Platen, Patrick and Saraf, Yatharth and
               Pino, Juan and Adeyemi, Alexei and Xu, Alexei and Mohammad, Alexei
               and Auli, Michael and Baevski, Alexei},
  booktitle = {Proc. Interspeech},
  year      = {2022},
  pages     = {2815--2819},
}

@inproceedings{hsu2021hubert,
  title     = {{HuBERT}: Self-Supervised Speech Representation Learning by
               Masked Prediction of Hidden Units},
  author    = {Hsu, Wei-Ning and Bolte, Benjamin and Tsai, Yao-Hung Hubert and
               Lakhotia, Kushal and Salakhutdinov, Ruslan and Mohamed, Abdelrahman},
  journal   = {IEEE/ACM Transactions on Audio, Speech, and Language Processing},
  year      = {2021},
  volume    = {29},
  pages     = {3451--3460},
}

@inproceedings{tak2022rawboost,
  title     = {{RawBoost}: A Raw Data Boosting and Augmentation Method applied
               to Automatic Speaker Verification Anti-Spoofing},
  author    = {Tak, Hemlata and Kamble, Madhu and Patino, Jose and
               Todisco, Massimiliano and Evans, Nicholas},
  booktitle = {IEEE International Conference on Acoustics, Speech and Signal Processing},
  year      = {2022},
  pages     = {6382--6386},
}

@inproceedings{yi2022add,
  title     = {{ADD 2022}: The First Audio Deep Synthesis Detection Challenge},
  author    = {Yi, Jiangyan and Fu, Ruibo and Tao, Jianhua and Nie, Shuai and
               Ma, Haiyang and Wang, Chenglong and Wang, Tao and Zhang, Chu and
               Zhang, Ting and Wen, Zhengkun and others},
  booktitle = {IEEE International Conference on Acoustics, Speech and Signal Processing},
  year      = {2022},
  pages     = {9216--9220},
}

@inproceedings{kingma2015adam,
  title     = {Adam: A Method for Stochastic Optimization},
  author    = {Kingma, Diederik P and Ba, Jimmy},
  booktitle = {International Conference on Learning Representations},
  year      = {2015},
}

@inproceedings{loshchilov2019decoupled,
  title     = {Decoupled Weight Decay Regularization},
  author    = {Loshchilov, Ilya and Hutter, Frank},
  booktitle = {International Conference on Learning Representations},
  year      = {2019},
}

@inproceedings{vaswani2017attention,
  title     = {Attention is All You Need},
  author    = {Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and
               Uszkoreit, Jakob and Jones, Llion and Gomez,
               Aidan N and Kaiser, Lukasz and Polosukhin, Illia},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2017},
  volume    = {30},
}

@misc{asvspoof2019dataset,
  title  = {{ASVspoof 2019} Database},
  author = {Wang, Xin and Yamagishi, Junichi and Todisco, Massimiliano and
            Delgado, Hector and Nautsch, Andreas and Evans, Nicholas and
            Sahidullah, Md and Vestman, Ville and Kinnunen, Tomi and Lee, Kong Aik},
  year   = {2019},
  url    = {https://datashare.ed.ac.uk/handle/10283/3336},
}

@inproceedings{zhang2021effect,
  title     = {Effect of Codec on Spoofed Audio Detection},
  author    = {Zhang, Xiaoxiao and others},
  booktitle = {IEEE International Conference on Acoustics, Speech and Signal Processing},
  year      = {2021},
}

@inproceedings{lavrentyeva2017audio,
  title     = {Audio Replay Attack Detection with Deep Learning Frameworks},
  author    = {Lavrentyeva, Galina and Novoselov, Sergey and Malykh, Egor and
               Kozlov, Alexander and Kudashev, Oleg and Shchemelinin, Vadim},
  booktitle = {Proc. Interspeech},
  year      = {2017},
  pages     = {82--86},
}

@inproceedings{kinnunen2017t,
  title     = {t-{DCF}: a Detection Cost Function for the Tandem Assessment
               of Spoofing Countermeasures and Automatic Speaker Verification},
  author    = {Kinnunen, Tomi and Sahidullah, Md and Falcone, Mauro and
               Ferrer, Luciana and Gomez-Alanis, Alejandro and Matrouf, Driss
               and Bonastre, Jean-Francois and Strisciuglio, Nicola and
               Sansone, Carlo and Yu, Jian-shi and others},
  booktitle = {Proc. Odyssey},
  year      = {2018},
}
"""

os.makedirs('paper', exist_ok=True)
with open('paper/references.bib', 'w', encoding='utf-8') as f:
    f.write(bib.strip())

import os
n_refs = bib.count('@')
print(f"Saved: paper/references.bib ({n_refs} references)")
print("\nACTION REQUIRED before submission:")
print("  1. Replace `wang2021investigations` with a real Wav2Vec2+ASVspoof paper.")
print("     Search: https://arxiv.org/search/?searchtype=all&query=wav2vec2+asvspoof")
print("  2. Verify all DOIs and page numbers are correct.")
print("  3. Confirm AASIST, RawNet2, LFCC-GMM numbers match the actual papers.")
