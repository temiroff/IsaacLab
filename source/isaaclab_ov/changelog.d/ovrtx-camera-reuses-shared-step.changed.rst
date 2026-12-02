* Changed OVRTX camera reads in the same physics step as another sensor's step to read their images from that step
  instead of rendering again with a zero time step, while nothing was written to the scene since. Synchronous
  rendering on a renderer-owned stage only.
