#version 460

// MeshLayerProbe: marks the layer the probe triangle reached.
layout(location = 0) out uint marked;

void main() {
	marked = 1u;
}
