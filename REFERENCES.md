# References

The code and documentation in this repository are covered by the MIT license in [LICENSE](LICENSE). The models, datasets and training script below are downloaded at run time, are not stored in this repository, and keep their own licenses. The papers at the end describe the published methods the two parts build on.

## Models

- **[Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)**, by CompVis, Stability AI and Runway. License: CreativeML OpenRAIL-M. Fine-tuned with LoRA in part 1, used for text to image and image to image, and used to create the AI-generated images in `samples/images/` and `images/`.
- **[BLIP](https://huggingface.co/Salesforce/blip-image-captioning-base)**, by Salesforce. License: BSD-3-Clause. Writes the captions in image to text.
- **[CLIP](https://huggingface.co/openai/clip-vit-base-patch32)**, by OpenAI. License: MIT, described in its model card as a research model. Turns the prompts into numbers for the from-scratch model in part 2.

## Datasets

- **[Oxford 102 Flowers](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/)**, by Maria-Elena Nilsback and Andrew Zisserman, read from the captioned copy [pranked03/flowers-blip-captions](https://huggingface.co/datasets/pranked03/flowers-blip-captions). Published for research use. Fine-tunes part 1.
- **[Caltech-UCSD Birds 200](https://www.vision.caltech.edu/datasets/cub_200_2011/)**, by Catherine Wah, Steve Branson, Peter Welinder, Pietro Perona and Serge Belongie, read from the captioned copy [anjunhu/naively_captioned_CUB2002011_train](https://huggingface.co/datasets/anjunhu/naively_captioned_CUB2002011_train). Published for research use. Fine-tunes part 1.
- **[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)**, by Han Xiao, Kashif Rasul and Roland Vollgraf at Zalando Research. License: MIT. Trains the from-scratch model in part 2.

The photos of the two research collections are not stored in this repository, and the notebooks' saved outputs show only generated images.

## Training script

- **[Diffusers](https://github.com/huggingface/diffusers)**, by Hugging Face. License: Apache 2.0. The notebook downloads its `train_text_to_image_lora.py` script at run time to train the LoRA in part 1.

## Libraries

PyTorch, Diffusers, Transformers, PEFT, Accelerate, Safetensors, Pillow and Streamlit, installed from `requirements.txt` or in the notebooks, keep their own licenses.

## Papers

- Maria-Elena Nilsback and Andrew Zisserman. *Automated Flower Classification over a Large Number of Classes.* ICVGIP 2008. The report describing Oxford 102 Flowers.
- Catherine Wah, Steve Branson, Peter Welinder, Pietro Perona and Serge Belongie. *The Caltech-UCSD Birds-200-2011 Dataset.* Technical report CNS-TR-2011-001, California Institute of Technology, 2011.
- Han Xiao, Kashif Rasul and Roland Vollgraf. *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms.* arXiv:1708.07747, 2017.
- Jonathan Ho, Ajay Jain and Pieter Abbeel. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020. DDPM, the training method of the from-scratch model.
- Jiaming Song, Chenlin Meng and Stefano Ermon. *Denoising Diffusion Implicit Models.* ICLR 2021. DDIM, the faster drawing method of the from-scratch model.
- Jonathan Ho and Tim Salimans. *Classifier-Free Diffusion Guidance.* NeurIPS 2021 Workshop on Deep Generative Models. How both parts follow the prompt.
- Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser and Björn Ommer. *High-Resolution Image Synthesis with Latent Diffusion Models.* CVPR 2022. The design behind Stable Diffusion.
- Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang and Weizhu Chen. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022. The fine-tuning method of part 1.
- Junnan Li, Dongxu Li, Caiming Xiong and Steven Hoi. *BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation.* ICML 2022. The captioning model.
- Alec Radford and others. *Learning Transferable Visual Models From Natural Language Supervision.* ICML 2021. The CLIP model.
