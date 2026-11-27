from torch import nn

class SeismicGNN(nn.Module):
    """
    Wrapper class combining the Baseline Encoder, Waveform Decoder, 
    and Auxiliary Prediction Heads for P/S arrivals and Back-Azimuth.
    """
    def __init__(self, encoder, decoder, aux_heads=False):
        super(SeismicGNN, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.aux_heads = aux_heads
        hidden_dim = encoder.hidden_dim

        if aux_heads:
            self.head_p_arrival = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, 1)
            )
            
            # 2. S-Wave Arrival Head (predicts scalar sample index / normalized time)
            self.head_s_arrival = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, 1)
            )
            
            # 3. Back-Azimuth Head (predicts 2D continuous [sin(rad), cos(rad)] vector)
            self.head_baz = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, 2)
            )

    def forward(self, x, pos, edge_index, mask_channel, batch=None):
        # 1. Get node latent representations (Shape: N, hidden_dim)
        h = self.encoder(x, pos, edge_index, mask_channel)
        
        # 2. Reconstruct waveform for masked target nodes.
        #    All decoders receive a common interface; coordinate-aware decoders
        #    additionally use pos and batch.
        waveform_out = self.decoder(
            h,
            mask_channel,
            pos=pos,
            batch=batch,
        )

        if self.aux_heads:
            # 3. Predict auxiliary targets across all nodes (or filter to target/observed nodes as needed)
            p_arrival_pred = self.head_p_arrival(h).squeeze(-1)  # Shape: (N,)
            s_arrival_pred = self.head_s_arrival(h).squeeze(-1)  # Shape: (N,)
            baz_pred = self.head_baz(h)                          # Shape: (N, 2)
            
            return {
                "waveform": waveform_out,
                "p_arrival": p_arrival_pred,
                "s_arrival": s_arrival_pred,
                "baz": baz_pred
            }
        else:
            return waveform_out