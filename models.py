""" Componets of the model
"""
import numpy as np
import torch.nn as nn
import torch
import torch.nn.functional as F
import dgl.nn.pytorch as dglnn


def xavier_init(m):
    if type(m) == nn.Linear:
        nn.init.xavier_normal_(m.weight)
        if m.bias is not None:
           m.bias.data.fill_(0.0)


class FeatureAttention(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.cross_attn = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.Tanh(),
        )
        self.feature_gate = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.Sigmoid()
        )
        self.layer_norm = nn.LayerNorm(feature_dim)

    def forward(self, x):
        cross_term = self.cross_attn(x)
        interacted = x * cross_term
        gate = self.feature_gate(interacted)

        output = self.layer_norm(x + interacted * gate)
        return output

class HGCN(nn.Module):
    def __init__(self, in_feats, out_feats, hid_feats, dropout, rel_names):
        super().__init__()
        self.line1 = LinearLayer(in_feats[0], out_feats)
        self.line2 = LinearLayer(in_feats[1], out_feats)
        self.HGCN_convolution = HGCN_convolution(out_feats, hid_feats, dropout, rel_names)
        self.feat_attn_sam = nn.Sequential(
            FeatureAttention(hid_feats[-1]),
            nn.Dropout(dropout)
        )
        self.feat_attn_gen = nn.Sequential(
            FeatureAttention(hid_feats[-1]),
            nn.Dropout(dropout)
        )

    def forward(self, graph):
        h = graph.ndata['feat']
        h_sam = self.line1(h['sam'])
        h_gen = self.line2(h['gen'])
        h['sam'] = h_sam
        h['gen'] = h_gen
        h = self.HGCN_convolution(graph, h)
        h['sam'] = self.feat_attn_sam(h['sam'])
        h['gen'] = self.feat_attn_gen(h['gen'])
        return h

class HGCN_convolution(nn.Module):
    def __init__(self, in_feats, hid_feats, dropout, rel_names):
        super().__init__()
        self.dropout=dropout
        self.conv1 = dglnn.HeteroGraphConv({
            rel: dglnn.GraphConv(in_feats, hid_feats[0])
            for rel in rel_names}, aggregate='sum')
        self.conv2 = dglnn.HeteroGraphConv({
            rel: dglnn.GraphConv(hid_feats[0], hid_feats[1])
            for rel in rel_names}, aggregate='sum')
        self.conv3 = dglnn.HeteroGraphConv({
            rel: dglnn.GraphConv(hid_feats[1], hid_feats[2])
            for rel in rel_names}, aggregate='sum')

    def forward(self, graph, inputs):
        h = self.conv1(graph, inputs)
        h = {k: F.leaky_relu(v,0.25) for k, v in h.items()}
        h = {k: F.dropout(v,self.dropout, training=self.training) for k, v in h.items()}
        h = self.conv2(graph, h)
        h = {k: F.leaky_relu(v,0.25) for k, v in h.items()}
        h = {k: F.dropout(v, self.dropout, training=self.training) for k, v in h.items()}
        h = self.conv3(graph, h)
        h = {k: F.leaky_relu(v,0.25) for k, v in h.items()}
        h = {k: F.dropout(v, self.dropout, training=self.training) for k, v in h.items()}
        return h

class LinearLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.clf = nn.Sequential(nn.Linear(in_dim, out_dim))
        self.clf.apply(xavier_init)

    def forward(self, x):
        x = self.clf(x)
        return x


class ViewAttention(nn.Module):
    def __init__(self, input_dim, num_views=3, num_heads=2, dropout=0.3):
        super().__init__()
        self.num_heads = num_heads
        self.query = nn.Linear(input_dim, input_dim * num_heads)
        self.key = nn.Linear(input_dim, input_dim * num_heads)
        self.value = nn.Linear(input_dim, input_dim * num_heads)
        self.out_proj = nn.Linear(input_dim * num_heads, input_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, V, D = x.shape
        Q = self.query(x).view(B, V, self.num_heads, D)
        K = self.key(x).view(B, V, self.num_heads, D)
        V_ = self.value(x).view(B, V, self.num_heads, D)
        attn_scores = (Q * K).sum(dim=-1) / (D ** 0.5)
        attn_weights = torch.softmax(attn_scores, dim=1).unsqueeze(-1)
        attn_output = (attn_weights * V_).sum(dim=1)
        attn_output = attn_output.view(B, -1)
        output = self.out_proj(attn_output)
        return output

class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing

    def forward(self, pred, target):
        logprobs = F.log_softmax(pred, dim=-1)
        nll_loss = -logprobs.gather(dim=-1, index=target.unsqueeze(1)).squeeze(1)
        smooth_loss = -logprobs.mean(dim=-1)
        return (self.confidence * nll_loss + self.smoothing * smooth_loss).mean()



class VCDN(nn.Module):
    def __init__(self, num_view, num_cls, hvcdn_dim):
        super().__init__()
        self.num_view = num_view
        self.num_cls = num_cls
        self.hvcdn_dim = hvcdn_dim
        self.model= nn.Sequential(
            nn.Linear(pow(num_cls, num_view), 512),
            nn.LeakyReLU(0.25),
            nn.Linear(512, 128),
            nn.LeakyReLU(0.25),
            nn.Linear(128, num_cls)
        )

        self.model.apply(xavier_init)

    def forward(self, in_list):
        num_view = len(in_list)
        for i in range(num_view):
            in_list[i] = torch.sigmoid(in_list[i])
        x = torch.reshape(torch.matmul(in_list[0].unsqueeze(-1), in_list[1].unsqueeze(1)),
                          (-1, pow(self.num_cls, 2), 1))
        for i in range(2, num_view):
            x = torch.reshape(torch.matmul(x, in_list[i].unsqueeze(1)), (-1, pow(self.num_cls, i + 1), 1))
        vcdn_feat = torch.reshape(x, (-1, pow(self.num_cls, num_view)))
        output = self.model(vcdn_feat)
        return output

class VCDN_RH(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_class, dropout, num_view, hvcdn_dim):
        super().__init__()
        self.views = len(in_dim)
        self.classes = num_class
        self.dropout = dropout

        self.VCDNClassifierLayer = nn.ModuleList([LinearLayer(hidden_dim[0], num_class) for _ in range(self.views)])
        self.classifier1 = Classifier_1(hidden_dim[0], num_class)
        self.classifier2 = Classifier_1(hidden_dim[0], num_class)
        self.classifier3 = Classifier_1(hidden_dim[0], num_class)
        self.view_attention = ViewAttention(input_dim=hidden_dim[0], num_views=self.views, num_heads=2, dropout=dropout)

        self.vcdn = VCDN(num_view, num_class, hvcdn_dim)
        self.criterion = LabelSmoothingCrossEntropy(smoothing=0.1)

    def forward(self, feature, label=None, infer=False):
        for view in range(self.views):
            feature[view] = F.relu(feature[view])
            feature[view] = F.dropout(feature[view], self.dropout, training=self.training)
        attn_input = torch.stack(feature, dim=1)
        fused_feature = self.view_attention(attn_input)
        v1 = self.classifier1(fused_feature)
        v2 = self.classifier2(fused_feature)
        v3 = self.classifier3(fused_feature)
        MMlogit = self.vcdn([v1, v2, v3])

        if infer:
            return MMlogit
        MMLoss = self.criterion(MMlogit, label)
        return MMLoss, MMlogit

    def infer(self, data_list):
        MMlogit = self.forward(data_list, infer=True)
        return MMlogit

class Classifier_1(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.clf = nn.Sequential(nn.Linear(in_dim, out_dim))
        self.clf.apply(xavier_init)

    def forward(self, x):
        x = self.clf(x)
        return x


def init_model_dict(num_view, num_class, dim_list,dim_gen_list, out_feat, dim_he_list, rel_names, dim_hc, model_dopout=0.5):
    model_dict = {}
    for i in range(num_view):
        model_dict["E{:}".format(i + 1)] = HGCN([dim_list[i],dim_gen_list[i]],out_feat, dim_he_list, model_dopout,rel_names)
        model_dict["C{:}".format(i+1)] = Classifier_1(dim_he_list[-1], num_class)
    model_dict["Fus"]=VCDN_RH(dim_list,[dim_he_list[-1]],num_class,model_dopout,num_view,dim_hc)
    return model_dict


def init_optim(num_view, model_dict, lr_e=1e-4):
    optim_dict = {}
    for i in range(num_view):
        optim_dict["C{:}".format(i+1)] = torch.optim.Adam(
                list(model_dict["E{:}".format(i+1)].parameters())+list(model_dict["C{:}".format(i+1)].parameters()),
                lr=lr_e)
    optim_dict["M"] = torch.optim.Adam(list(model_dict["Fus"].parameters()),lr=lr_e)

    return optim_dict