import math
import torch
import torch.nn as nn
from torchgpipe import GPipe

# pylint: disable=arguments-differ

class Embedding(nn.Module):
    def __init__(self,input_dim, output_dim):
        super(Embedding, self).__init__()
        self.embedding=nn.Sequential(
            nn.Linear(input_dim, output_dim // 16),
            nn.SiLU(),
            nn.Linear(output_dim // 16, output_dim // 4), 
            nn.SiLU(),
            nn.Linear(output_dim // 4, output_dim),
            nn.SiLU(),
        )

    def forward(self, x):
        return self.embedding(x)

class Encoding(nn.Module):
    def __init__(self,coords_dim, output_dim):
        super(Encoding, self).__init__()
        self.encoding=nn.Sequential(
            nn.Linear(coords_dim, output_dim // 16),
            nn.SiLU(),
            nn.Linear(output_dim // 16, output_dim // 4), 
            nn.SiLU(),
            nn.Linear(output_dim // 4, output_dim),
            nn.SiLU(),
        )

    def forward(self, x):
        return self.encoding(x)

def partition(n, m):
    base = n // m
    remainder = n % m
    partitions = [base + 1 if i < remainder else base for i in range(m)]
    return partitions[::-1]


def initialize_weight(x):
    nn.init.xavier_uniform_(x.weight)
    if x.bias is not None:
        nn.init.constant_(x.bias, 0)


class FeedForwardNetwork(nn.Module):
    def __init__(self, hidden_size, filter_size, dropout_rate):
        super(FeedForwardNetwork, self).__init__()

        self.layer1 = nn.Linear(hidden_size, filter_size)
        self.relu = nn.SiLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.layer2 = nn.Linear(filter_size, hidden_size)

        initialize_weight(self.layer1)
        initialize_weight(self.layer2)

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.layer2(x)
        return x


class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_size, dropout_rate, head_size=8):
        super(MultiHeadAttention, self).__init__()

        self.head_size = head_size

        self.att_size = att_size = hidden_size // head_size
        self.scale = att_size ** -0.5

        self.linear_q = nn.Linear(hidden_size, head_size * att_size, bias=False)
        self.linear_k = nn.Linear(hidden_size, head_size * att_size, bias=False)
        self.linear_v = nn.Linear(hidden_size, head_size * att_size, bias=False)
        initialize_weight(self.linear_q)
        initialize_weight(self.linear_k)
        initialize_weight(self.linear_v)

        self.att_dropout = nn.Dropout(dropout_rate)

        self.output_layer = nn.Linear(head_size * att_size, hidden_size,
                                      bias=False)
        initialize_weight(self.output_layer)

    def forward(self, q, k, v):
        orig_q_size = q.size()

        d_k = self.att_size
        d_v = self.att_size
        batch_size = q.size(0)

        # head_i = Attention(Q(W^Q)_i, K(W^K)_i, V(W^V)_i)
        q = self.linear_q(q).view(batch_size, -1, self.head_size, d_k)
        k = self.linear_k(k).view(batch_size, -1, self.head_size, d_k)
        v = self.linear_v(v).view(batch_size, -1, self.head_size, d_v)

        q = q.transpose(1, 2)                  # [b, h, q_len, d_k]
        v = v.transpose(1, 2)                  # [b, h, v_len, d_v]
        k = k.transpose(1, 2).transpose(2, 3)  # [b, h, d_k, k_len]

        # Scaled Dot-Product Attention.
        # Attention(Q, K, V) = softmax((QK^T)/sqrt(d_k))V
        q.mul_(self.scale)
        x = torch.matmul(q, k)  # [b, h, q_len, k_len]
        x = torch.softmax(x, dim=3)
        x = self.att_dropout(x)
        x = x.matmul(v)  # [b, h, q_len, attn]

        x = x.transpose(1, 2).contiguous()  # [b, q_len, h, attn]
        x = x.view(batch_size, -1, self.head_size * d_v)

        x = self.output_layer(x)

        assert x.size() == orig_q_size
        return x


class EncoderLayer(nn.Module):
    def __init__(self, hidden_size, filter_size, dropout_rate):
        super(EncoderLayer, self).__init__()

        self.self_attention_norm = nn.LayerNorm(hidden_size, eps=1e-6)
        self.self_attention = MultiHeadAttention(hidden_size, dropout_rate)
        self.self_attention_dropout = nn.Dropout(dropout_rate)

        self.ffn_norm = nn.LayerNorm(hidden_size, eps=1e-6)
        self.ffn = FeedForwardNetwork(hidden_size, filter_size, dropout_rate)
        self.ffn_dropout = nn.Dropout(dropout_rate)

    def forward(self, x):  # pylint: disable=arguments-differ
        y = self.self_attention_norm(x)
        y = self.self_attention(y.detach(), y.detach(), y)
        y = self.self_attention_dropout(y)
        x = x + y

        y = self.ffn_norm(x)
        y = self.ffn(y)
        y = self.ffn_dropout(y)
        x = x + y
        return x


class Encoder(nn.Module):
    def __init__(self, hidden_size, filter_size, dropout_rate, n_layers, devices):
        super(Encoder, self).__init__()

        self.devices = devices

        partitions = partition(n_layers, len(devices))
        encoders = [EncoderLayer(hidden_size, filter_size, dropout_rate)
                    for _ in range(n_layers)]
        self.layers = GPipe(nn.Sequential(*encoders), balance=partitions, devices=devices)

    def forward(self, inputs):
        encoder_output = self.layers(inputs)
        return encoder_output.to(self.devices[0])


class TransformerEncoder(nn.Module):
    def __init__(self, devices, input_size, output_size, coords_size,
                 n_layers=6,
                 hidden_size=512,
                 filter_size=2048,
                 dropout_rate=0.1):
        super(TransformerEncoder, self).__init__()

        self.devices = devices

        self.hidden_size = hidden_size
        # self.emb_scale = hidden_size ** 0.5

        self.i_vocab_embedding = Embedding(input_size, hidden_size).to(self.devices[0])
        self.get_position_encoding = Encoding(coords_size, hidden_size).to(self.devices[0])

        self.i_emb_dropout = nn.Dropout(dropout_rate).to(self.devices[0])

        self.encoder = Encoder(hidden_size, filter_size,
                                dropout_rate, n_layers, self.devices)
        
        self.last_linear = nn.Linear(hidden_size + 1, output_size).to(self.devices[0])

        # # For positional encoding
        # num_timescales = self.hidden_size // 2
        # max_timescale = 10000.0
        # min_timescale = 1.0
        # log_timescale_increment = (
        #     math.log(float(max_timescale) / float(min_timescale)) /
        #     max(num_timescales - 1, 1))
        # inv_timescales = min_timescale * torch.exp(
        #     torch.arange(num_timescales, dtype=torch.float32) *
        #     -log_timescale_increment)
        # self.register_buffer('inv_timescales', inv_timescales)

    def forward(self, inputs, coords, tar_t):
        return self.encode(inputs, coords, tar_t)

    def encode(self, inputs, coords, tar_t):
        # Input embedding
        input_embedded = self.i_vocab_embedding(inputs)
        # input_embedded = input_embedded * self.emb_scale
        input_embedded = input_embedded + self.get_position_encoding(coords)
        input_embedded = self.i_emb_dropout(input_embedded)

        encoder_output = self.encoder(input_embedded)
        encoder_output = torch.cat([encoder_output, tar_t], dim=-1)
        return self.last_linear(encoder_output)

    # def get_position_encoding(self, x):
    #     max_length = x.size()[1]
    #     position = torch.arange(max_length, dtype=torch.float32,
    #                             device=x.device)
    #     scaled_time = position.unsqueeze(1) * self.inv_timescales.unsqueeze(0)
    #     signal = torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)],
    #                        dim=1)
    #     signal = F.pad(signal, (0, 0, 0, self.hidden_size % 2))
    #     signal = signal.view(1, max_length, self.hidden_size)
    #     return signal