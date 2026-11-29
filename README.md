# Overview

The Deformation Autoencoder has 2 variants: DAC-C and DAC-D. DAC-C is a classifier model which aims to classify
different surface types, as well as if contact is happening, via a fish-eye lens in the interior of a wheel. DAC-D is
a discriminative model which aims to generate a displacement field, modelling pressure points applied to a soft body, from the
perspective of the same fish eye lens.

Both DAC-C and DAC-D, when disregarding the task head, use a MobileNetV2 architecture due to the embedded deployment of both variants. The device both variants are deployed on is an ESP32-S3.
