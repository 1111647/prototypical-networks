import os
import glob
import random
from functools import partial

from PIL import Image
import torch
import numpy as np

from torchnet.dataset import ListDataset, TransformDataset
from torchnet.transform import compose

from protonets.data.base import convert_dict, CudaTransform, EpisodicBatchSampler, SequentialBatchSampler

HAM_DATA_DIR = '/content/drive/MyDrive/HAM10000/ham_split'

HAM_CACHE = {}

def load_class_images(d):
    key = f"{d['split']}_{d['class']}"

    if key not in HAM_CACHE:
        class_dir = os.path.join(HAM_DATA_DIR, d['split'], d['class'])
        image_paths = glob.glob(os.path.join(class_dir, '*.jpg'))

        images = []
        for path in image_paths:
            img = Image.open(path).convert('RGB')
            img = img.resize((84, 84))
            img = np.array(img, dtype=np.float32) / 255.0
            img = torch.from_numpy(img).permute(2, 0, 1)
            images.append(img)

        HAM_CACHE[key] = torch.stack(images)

    return {'class': d['class'], 'data': HAM_CACHE[key]}
def extract_episode(n_support, n_query, d):
    n_examples = d['data'].size(0)

    if n_query == -1:
        n_query = n_examples - n_support

    total_needed = n_support + n_query

    # 🔥 如果类别样本不足，允许重复采样
    if n_examples < total_needed:
        example_inds = torch.randint(0, n_examples, (total_needed,))
    else:
        example_inds = torch.randperm(n_examples)[:total_needed]

    support_inds = example_inds[:n_support]
    query_inds = example_inds[n_support:]

    xs = d['data'][support_inds]
    xq = d['data'][query_inds]

    return {
        'class': d['class'],
        'xs': xs,
        'xq': xq
    }
def load(opt, splits):

    ret = {}

    for split in splits:

        if split in ['val', 'test'] and opt['data.test_way'] != 0:
            n_way = opt['data.test_way']
        else:
            n_way = opt['data.way']

        if split in ['val', 'test'] and opt['data.test_shot'] != 0:
            n_support = opt['data.test_shot']
        else:
            n_support = opt['data.shot']

        if split in ['val', 'test'] and opt['data.test_query'] != 0:
            n_query = opt['data.test_query']
        else:
            n_query = opt['data.query']

        if split in ['val', 'test']:
            n_episodes = opt['data.test_episodes']
        else:
            n_episodes = opt['data.train_episodes']

        class_names = os.listdir(os.path.join(HAM_DATA_DIR, split))

        transforms = [
            partial(convert_dict, 'class'),
            partial(lambda d: {'class': d['class'], 'split': split}),
            load_class_images,
            partial(extract_episode, n_support, n_query)
        ]

        if opt['data.cuda']:
            transforms.append(CudaTransform())

        transforms = compose(transforms)

        ds = TransformDataset(ListDataset(class_names), transforms)

        if opt['data.sequential']:
            sampler = SequentialBatchSampler(len(ds))
        else:
            sampler = EpisodicBatchSampler(len(ds), n_way, n_episodes)

        ret[split] = torch.utils.data.DataLoader(
            ds,
            batch_sampler=sampler,
            num_workers=0
        )

    return ret