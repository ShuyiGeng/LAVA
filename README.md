# Language as an Anchor: Preserving Relative Visual Geometry for Domain Incremental Learning (LAVA)

Official code for the our paper: Language as an Anchor: **Preserving Relative Visual Geometry for Domain Incremental Learning (LAVA)**.

![LAVA.png](LAVA.png)



## Installation
Create the virtual environment for LAVA.

```python
conda create -n LAVA python=3.9
conda activate LAVA
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```


## Dataset preparation
This work primarily utilizes DomainNet, ImageNet-R, ImageNet-C, and ImageNet-Mix. Among them, DomainNet, ImageNet-R, and ImageNet-C are existing datasets. ImageNet-Mix is a dataset we constructed based on ImageNet-R and ImageNet-C. And you can download DomainNet at [here](https://ai.bu.edu/M3SDA/), ImageNet-R at [here](https://github.com/hendrycks/imagenet-r?tab=readme-ov-file) and ImageNet-C at [here](https://github.com/hendrycks/robustness?tab=readme-ov-file). 

To facilitate your use of our code, we have included the training-testing sample split files for each domain of each dataset in ./utils/image_list/.

Confirm the file directory as shown below:
```
domainnet
├── clipart
│   ├── aircraft_carrier
│   ├── airplane
│   ... ...
├── clipart_test.txt
├── clipart_train.txt
├── infograph
│   ├── aircraft_carrier
│   ├── airplane
│   ... ...
├── infograph_test.txt
├── infograph_train.txt
├── painting
│   ├── aircraft_carrier
│   ├── airplane
│   ... ...
... ...
```

```
ImageNet-R
├── n01443537
│   ├── art_0.jpg
|   ... ...
├── n01484850
│   ├── art_0.jpg
│   ... ...
... ...
```

```
ImageNet-C
├── brightness
│   ├── 1
│   ├── 2
│   ... ...
├── contrast
│   ├── 1
│   ├── 2
│   ... ...
├── defocus_blur
│   ├── 1
│   ├── 2
│   ... ...
... ...
```

Then your data directory should be organized in the following format:

**your_data_path**:
* *DomainNet*
* *ImageNet-R*
* *ImageNet-C*




## Training:

Please change the `data_path` in the config files to the locations of the datasets。   

Feel free to change the parameters in the config files, following scripts will reproduce the main results in our paper.


```
sh sh/LAVA/DomainNet.sh
sh sh/LAVA/ImageNet-R.sh
sh sh/LAVA/ImageNet-C.sh
sh sh/LAVA/ImageNet-Mix.sh
```

You can view our training logs under the `log` directory for each benchmark.



## Results
The following results were obtained with a single NVIDIA 4090 GPU:
![results.png](results.png)


## Acknowledgments

We thank the following repos providing helpful components/functions in our work.

- [PyCIL](https://github.com/G-U-N/PyCIL)
- [CLIP](https://github.com/openai/CLIP)
- [S-Prompts](https://github.com/iamwangyabin/S-Prompts)

