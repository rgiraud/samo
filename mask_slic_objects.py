import os
import time
import numpy as np
import skimage.segmentation
from skimage.io import imsave
import cv2
import matplotlib.pyplot as plt

import utils
from dataset import BSDS


VERBOSE = True

DATASET = 'BSD_sp_noise'
DATASET = 'KITTI'

in_dir = './results/'+DATASET+'/sam_label_maps'
out_dir = './results/'+DATASET+'/mask_slic_sam'
if not os.path.exists(out_dir):
    os.makedirs(out_dir)

points_mode = 'grid'
#points_mode = 'gt_center'
if points_mode not in ('grid', 'gt_center'):
    raise ValueError('points_mode should be `grid` or `gt_center`')

nearest_neighbor_artefacts = 1


def enforce_connectivity_random(mask_slic_label_map, artefacts, n_sp, min_size_factor = 0.1, max_size_factor = 3):
    # Assign random labels to artefacts
    unique_labels = np.unique(mask_slic_label_map)
    print("hello")
    print(unique_labels)
    n = int(np.sum(artefacts == 1))
    mask_slic_label_map[artefacts == 1] = np.random.choice(unique_labels, n)
    print("sdcsdv")
    # Apply enforce connectivity
    segment_size = h*w/n_sp #np.sqrt(h * w)
    start_label = 0
    min_size = int(min_size_factor * segment_size)
    max_size = int(max_size_factor * segment_size)
    mask_slic_label_map_enforce = skimage.segmentation.slic_superpixels._enforce_label_connectivity_cython(mask_slic_label_map[np.newaxis], min_size, max_size, start_label=start_label)[0]
    return mask_slic_label_map_enforce


bsd = BSDS('./BSDS/data', split='test', preprocess=False)
#bsd = BSDS('../SP_NEW/data/NYUV2', split='test', ext='png', preprocess=False)
#bsd = BSDS('../SP_NEW/data/SBD', split='test', ext='jpg', preprocess=False)
#bsd = BSDS('../SP_NEW/data/SUNRGBD', split='test', ext='png', preprocess=False)
bsd = BSDS('../SP_NEW/data/'+DATASET, split='test', ext='png', preprocess=False)
#bsd = BSDS('../SP_NEW/data/BSD_sp_noise', split='test', ext='png', preprocess=False)

pp = []
#for k, (image, annotations) in enumerate(bsd):
for k, (image) in enumerate(bsd):
    
    print(k)
    h, w = image.shape[:2]
    image_fname = bsd.images_list[k].split('/')[-1]
    
    n_sp_sam = int(np.sqrt(h * w))
    label_map_fname = os.path.join(in_dir, image_fname.split('.')[0] + f'_{n_sp_sam}.npy')
    label_map = np.load(label_map_fname)

    #pp.append((np.unique(label_map)).shape[0])
    
    #print(pp)
    #print(np.mean(pp))

    #if (1):
    onehot = utils.labelmap2onehot(label_map)
    onehot, artefacts = onehot[1:], onehot[0]

    image_fname = image_fname.split('.')[0]

    np_range = [50, 100, 150, 250, 350, 500, 650, 800, 1000, 1250, 1500, 2000]
    np_range = [150, 250, 350, 500, 650, 800, 1000, 1250, 1500]
    #np_range = [50, 100, 150, 250, 350, 500, 650, 800, 1000]
    #np_range = [250]

    compactness_range = [5.]
    #compactness_range = [0.01, 0.1, 1, 2, 3.5, 5, 7.5, 10, 30, 100]

    #Bilateral filtering
    image = cv2.bilateralFilter(image, 7, 40, 190)  #0.05, 5  

    for n_sp in np_range:

        artefacts_i = np.copy(artefacts)
        
        #n_sp = int(np.sqrt(h * w))
        for compactness in compactness_range:

            if points_mode == 'grid':           

                tic = time.time()
                mask_slic_label_map = utils.mask_slic_objects(image, onehot, sp_size=n_sp,
                                                        compactness=compactness,
                                                        relabel=False)
                                                        
                toc = time.time()
                if VERBOSE:
                    print(f'Time to apply Mask SLIC: {toc - tic:.2f} s')

                #Merge artefacts into SAM objects using SP
                if (1):
                    merged_objects_label_map = utils.merge_artefacts_from_sp(image, label_map, mask_slic_label_map)
                    merged_objects_label_map = enforce_connectivity_random(merged_objects_label_map, np.zeros((h,w)), n_sp, min_size_factor = 0.1, max_size_factor = 1000)
                    merged_objects_label_map = utils.reorder_label_map(merged_objects_label_map)
                    #centroids = []
                    #centroids_labels = []
                    #for i in range(np.max(merged_objects_label_map)):
                    #    map_i = merged_objects_label_map==i
                    #    centroids_i, steps = skimage.segmentation.slic_superpixels._get_mask_centroids(mask=map_i, n_centroids=n_sp, multichannel=False)
                    #    centroids.append(centroids_i)
                    #    centroids_labels.append(i)
                    #np.save(f'{out_dir}/{image_fname}_{n_sp}_centroids.npy', centroids)
                    #np.save(f'{out_dir}/{image_fname}_{n_sp}_centroids_labels.npy', centroids_labels)
                    np.save(f'{out_dir}/{image_fname}_sam_map_completed.npy', merged_objects_label_map)
            
                #if (k==3):
                #    np.save(f'{out_dir}/{image_fname}_{n_sp}_justmask.npy', mask_slic_label_map)   

                #mask-SLIC
                if(nearest_neighbor_artefacts):
                    tic = time.time()
                    mask_slic_label_map, artefacts_i = utils.mask_local_nearest_neighbor(mask_slic_label_map, image, artefacts_i, win_s=4)
                    toc = time.time()
                    if VERBOSE:
                        print(f'Time to merge artefacts with local K-means: {toc - tic:.2f} s')
                
                if (k==3):
                    np.save(f'{out_dir}/{image_fname}_{n_sp}_noenforce.npy', mask_slic_label_map)   

                tic = time.time()
                mask_slic_label_map_enforce = enforce_connectivity_random(mask_slic_label_map, artefacts_i, n_sp)
                toc = time.time()
                if VERBOSE:
                    print(f'Time for enforce connectivity: {toc - tic:.2f} s')

                np.save(f'{out_dir}/{image_fname}_label_{n_sp}.npy', mask_slic_label_map_enforce)
                print(f'{out_dir}/{image_fname}_{n_sp}_{compactness}.npy')
                #np.save(f'{out_dir}/{image_fname}_{n_sp}_{compactness}.npy', mask_slic_label_map_enforce)
                #print(f'{out_dir}/{image_fname}_{n_sp}_{compactness}.npy')

            elif points_mode =='gt_center':
                for (a, annotation) in enumerate(annotations):
                    label_map_fname = os.path.join(in_dir, image_fname.split('.')[0] + f'_{n_sp}_{a:02d}.npy')
                    label_map = np.load(label_map_fname)
                    onehot = utils.labelmap2onehot(label_map)
                    onehot, artefacts = onehot[1:], onehot[0]
                    tic = time.time()
                    mask_slic_label_map = utils.mask_slic_objects(image, onehot, sp_size=n_sp,
                                                            compactness=compactness,
                                                            relabel=False)
                    toc = time.time()
                    if VERBOSE:
                        print(f'Time to apply Mask SLIC: {toc - tic:.2f} s')

                    if(nearest_neighbor_artefacts):
                        tic = time.time()
                        mask_slic_label_map, artefacts = utils.mask_local_nearest_neighbor(mask_slic_label_map, image, artefacts, win_s=4)
                        toc = time.time()
                        if VERBOSE:
                            print(f'Time to merge artefacts with local K-means: {toc - tic:.2f} s')

                    tic = time.time()
                    mask_slic_label_map_enforce = enforce_connectivity_random(mask_slic_label_map, artefacts)
                    toc = time.time()
                    if VERBOSE:
                        print(f'Time for enforce connectivity: {toc - tic:.2f} s')

                    image_fname = image_fname.split('.')[0]
                    np.save(f'{out_dir}/{image_fname}_{n_sp}_{a:02d}.npy', mask_slic_label_map_enforce)

                    boundaries = skimage.segmentation.mark_boundaries(image, mask_slic_label_map_enforce)
                    boundaries = (boundaries * 255).astype(np.uint8)
                    imsave(f'{out_dir}/{image_fname}_{n_sp}_{a:02d}.png', boundaries)
