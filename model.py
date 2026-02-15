import torch
import torch.nn as nn
from transformers import BertModel

class BERT_BiLSTM(nn.Module):
    def __init__(
        self,
        bert_model_name="bert-base-uncased",
        hidden_dim=128,
        num_layers=1,
        num_classes=3,
        dropout=0.3
    ):
        super(BERT_BiLSTM, self).__init__()

        self.bert = BertModel.from_pretrained(bert_model_name)

        self.lstm = nn.LSTM(
            input_size=self.bert.config.hidden_size,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        last_hidden = outputs.last_hidden_state
        lstm_out, _ = self.lstm(last_hidden)

        lstm_out = lstm_out[:, -1, :]
        out = self.dropout(lstm_out)
        out = self.fc(out)

        return out
