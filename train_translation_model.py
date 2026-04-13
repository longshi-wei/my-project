#!/usr/bin/env python3
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import re
import os
from collections import Counter

# 定义Transformer模型
class TransformerModel(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=256, nhead=4, 
                 num_encoder_layers=3, num_decoder_layers=3, dim_feedforward=512):
        super(TransformerModel, self).__init__()
        self.d_model = d_model
        
        # 嵌入层
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
        
        # 位置编码
        self.src_pos_encoder = nn.Embedding(1000, d_model)
        self.tgt_pos_encoder = nn.Embedding(1000, d_model)
        
        # Transformer模型
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward
        )
        
        # 输出层
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)
        
        # 词汇表大小
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
    
    def forward(self, src, tgt):
        # 确保输入是整数类型
        src = src.long()
        tgt = tgt.long()
        
        # 添加位置编码
        src_pos = torch.arange(0, src.size(1)).unsqueeze(0).repeat(src.size(0), 1).to(src.device)
        tgt_pos = torch.arange(0, tgt.size(1)).unsqueeze(0).repeat(tgt.size(0), 1).to(tgt.device)
        
        # 嵌入和位置编码
        src_embedded = self.src_embedding(src) + self.src_pos_encoder(src_pos)
        tgt_embedded = self.tgt_embedding(tgt) + self.tgt_pos_encoder(tgt_pos)
        
        # 生成掩码
        src_mask = None
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt.size(1)).to(tgt.device)
        
        # Transformer前向传播
        output = self.transformer(src_embedded.transpose(0, 1), tgt_embedded.transpose(0, 1), 
                                 src_mask, tgt_mask)
        
        # 输出层
        output = self.fc_out(output.transpose(0, 1))
        return output

# 数据集类
class TranslationDataset(Dataset):
    def __init__(self, src_sentences, tgt_sentences, src_vocab, tgt_vocab):
        self.src_sentences = src_sentences
        self.tgt_sentences = tgt_sentences
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
    
    def __len__(self):
        return len(self.src_sentences)
    
    def __getitem__(self, idx):
        src = self.src_sentences[idx]
        tgt = self.tgt_sentences[idx]
        
        # 将句子转换为索引
        src_indices = [self.src_vocab.get(word, self.src_vocab['<unk>']) for word in src.split()]
        tgt_indices = [self.tgt_vocab.get(word, self.tgt_vocab['<unk>']) for word in tgt.split()]
        
        # 添加特殊标记
        src_indices = [self.src_vocab['<bos>']] + src_indices + [self.src_vocab['<eos>']]
        tgt_indices = [self.tgt_vocab['<bos>']] + tgt_indices + [self.tgt_vocab['<eos>']]
        
        return torch.tensor(src_indices), torch.tensor(tgt_indices)

# 词汇表类
class Vocabulary:
    def __init__(self, max_size=1000):
        self.word2idx = {'<pad>': 0, '<bos>': 1, '<eos>': 2, '<unk>': 3}
        self.idx2word = {0: '<pad>', 1: '<bos>', 2: '<eos>', 3: '<unk>'}
        self.size = 4
        self.max_size = max_size
    
    def add_word(self, word):
        if word not in self.word2idx and self.size < self.max_size:
            self.word2idx[word] = self.size
            self.idx2word[self.size] = word
            self.size += 1
    
    def build_vocab(self, sentences):
        # 统计单词频率
        word_freq = Counter()
        for sentence in sentences:
            for word in sentence.split():
                word_freq[word] += 1
        
        # 按频率排序，只保留最常见的单词
        sorted_words = [word for word, _ in word_freq.most_common(self.max_size - 4)]  # 减去特殊标记的数量
        
        # 添加单词到词汇表
        for word in sorted_words:
            self.add_word(word)

# 数据预处理
def preprocess(text):
    # 转换为小写
    text = text.lower()
    # 移除标点
    text = re.sub(r'[!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~]', '', text)
    # 移除多余的空格
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# 填充序列
def pad_sequences(batch):
    src_batch, tgt_batch = zip(*batch)
    
    # 计算最大长度
    max_src_len = max(len(seq) for seq in src_batch)
    max_tgt_len = max(len(seq) for seq in tgt_batch)
    
    # 填充
    padded_src = []
    padded_tgt = []
    
    for src in src_batch:
        padding = [0] * (max_src_len - len(src))
        padded_src.append(torch.cat([src, torch.tensor(padding)]))
    
    for tgt in tgt_batch:
        padding = [0] * (max_tgt_len - len(tgt))
        padded_tgt.append(torch.cat([tgt, torch.tensor(padding)]))
    
    return torch.stack(padded_src), torch.stack(padded_tgt)

# 准备示例数据
def prepare_sample_data():
    # 德语-英语双语示例数据
    de_en_pairs = [
        ("hallo welt", "hello world"),
        ("ich liebe dich", "i love you"),
        ("danke schön", "thank you"),
        ("bitte schön", "you're welcome"),
        ("ja", "yes"),
        ("nein", "no"),
        ("gut", "good"),
        ("schlecht", "bad"),
        ("schnell", "fast"),
        ("langsam", "slow"),
        ("groß", "big"),
        ("klein", "small"),
        ("hoch", "high"),
        ("niedrig", "low"),
        ("warm", "warm"),
        ("kalt", "cold"),
        ("freund", "friend"),
        ("feind", "enemy"),
        ("haus", "house"),
        ("auto", "car"),
        ("baum", "tree"),
        ("blume", "flower"),
        ("hund", "dog"),
        ("katze", "cat"),
        ("mensch", "human"),
        ("tier", "animal"),
        ("essen", "eat"),
        ("trinken", "drink"),
        ("schlafen", "sleep"),
        ("arbeiten", "work"),
        ("spielen", "play"),
        ("laufen", "run"),
        ("gehen", "go"),
        ("kommen", "come"),
        ("bleiben", "stay"),
        ("sein", "be"),
        ("haben", "have"),
        ("machen", "make"),
        ("sehen", "see"),
        ("hören", "hear"),
        ("fühlen", "feel"),
        ("denken", "think"),
        ("sagen", "say"),
        ("fragen", "ask"),
        ("antworten", "answer"),
        ("der frühe vogel fängt den wurm", "the early bird catches the worm"),
        ("die zweite maus bekommt den käse", "the second mouse gets the cheese"),
        ("the best way to predict the future is to create it", "der beste weg die zukunft vorherzusagen ist sie zu schaffen"),
        ("how are you", "wie geht es dir"),
        ("i am fine", "mir geht es gut"),
        ("where are you from", "woher kommst du"),
        ("i am from china", "ich komme aus china"),
        ("what is your name", "wie heißt du"),
        ("my name is john", "mein name ist john"),
        ("nice to meet you", "freut mich dich kennenzulernen"),
        ("good morning", "guten morgen"),
        ("good afternoon", "guten tag"),
        ("good evening", "guten abend"),
        ("good night", "gute nacht"),
        ("goodbye", "auf wiedersehen"),
        ("see you later", "bis später"),
        ("i understand", "ich verstehe"),
        ("i don't understand", "ich verstehe nicht"),
        ("please speak slowly", "bitte sprich langsam"),
        ("could you repeat that", "könntest du das wiederholen"),
        # 扩展数据开始
        ("die katze ist auf dem tisch", "the cat is on the table"),
        ("der hund barkt laut", "the dog barks loudly"),
        ("das mädchen spielt mit dem ball", "the girl is playing with the ball"),
        ("der mann liest eine zeitung", "the man is reading a newspaper"),
        ("die frau kocht ein essen", "the woman is cooking a meal"),
        ("die kinder spielen im garten", "the children are playing in the garden"),
        ("der lehrer unterrichtet die schüler", "the teacher is teaching the students"),
        ("die schülerin lernen mathe", "the student is learning math"),
        ("der arzt behandelt den patienten", "the doctor is treating the patient"),
        ("die krankenschwester hilft den kranken", "the nurse is helping the sick"),
        ("der ingenieur baut ein haus", "the engineer is building a house"),
        ("die architektin entwirft ein gebäude", "the architect is designing a building"),
        ("der koch bereitet das essen vor", "the chef is preparing the meal"),
        ("die Kellnerin serviert die gerichte", "the waitress is serving the dishes"),
        ("der polizist patrouilliert die straße", "the policeman is patrolling the street"),
        ("die feuerwehrleute löschen das feuer", "the firefighters are extinguishing the fire"),
        ("der astronaut fliegt ins weltall", "the astronaut is flying into space"),
        ("die wissenschaftlerin macht eine experiment", "the scientist is doing an experiment"),
        ("der musiker spielt das piano", "the musician is playing the piano"),
        ("die Sängerin singt ein lied", "the singer is singing a song"),
        ("der maler malt ein bild", "the painter is painting a picture"),
        ("die Schriftstellerin schreibt ein buch", "the writer is writing a book"),
        ("der sportler trainiert für den wettkampf", "the athlete is training for the competition"),
        ("die tanzerin tanzt im theater", "the dancer is dancing in the theater"),
        ("der pilot fliegt das flugzeug", "the pilot is flying the airplane"),
        ("die stewardess bedient die passagiere", "the flight attendant is serving the passengers"),
        ("der zahnarzt behandelt die zähne", "the dentist is treating the teeth"),
        ("die apothekerin gibt das medikament aus", "the pharmacist is dispensing the medicine"),
        ("der buchhändler verkauft bücher", "the bookseller is selling books"),
        ("die verkäuferin hilft den kunden", "the saleswoman is helping the customers"),
        ("der bankangestellte bearbeitet die Transaktionen", "the banker is processing the transactions"),
        ("die journalistin berichtet über das ereignis", "the journalist is reporting on the event"),
        ("der fotograf nimmt ein foto auf", "the photographer is taking a photo"),
        ("die videografin dreht einen film", "the videographer is shooting a film"),
        ("der programmierer schreibt code", "the programmer is writing code"),
        ("die designerin erstellt ein logo", "the designer is creating a logo"),
        ("der marketinger entwickelt eine kampagne", "the marketer is developing a campaign"),
        ("die lektorin korrigiert den text", "the editor is correcting the text"),
        ("der übersetzer übersetzt den text", "the translator is translating the text"),
        ("die Dolmetscherin übersetzt live", "the interpreter is translating live"),
        ("der coach trainiert das team", "the coach is training the team"),
        ("die beraterin gibt rat", "the consultant is giving advice"),
        ("der leiter führt das projekt", "the manager is leading the project"),
        ("die assistentin hilft dem chef", "the assistant is helping the boss"),
        ("der gärtner pflegt den garten", "the gardener is tending the garden"),
        ("die tierärztin behandelt die tiere", "the veterinarian is treating the animals"),
        ("der zimmermann baut ein schrank", "the carpenter is building a cabinet"),
        ("die schusterin repariert die schuhe", "the cobbler is repairing the shoes"),
        ("der elektriker repariert die stromversorgung", "the electrician is repairing the power supply"),
        ("die klempnerin repariert die rohre", "the plumber is repairing the pipes"),
        ("der schweizer backt brot", "the baker is baking bread"),
        ("die konfektionärin näht kleidung", "the tailor is sewing clothes"),
        ("der metallarbeiter schweißt bleche", "the metalworker is welding sheets"),
        ("die glaserin schneidet glas", "the glazier is cutting glass"),
        ("der jäger jagt tiere", "the hunter is hunting animals"),
        ("die fischerin fängt fische", "the fisherwoman is catching fish"),
        ("der farmer bewirtschaftet den bauernhof", "the farmer is managing the farm"),
        ("die landwirtin pflanzt gewächse", "the farmer is planting crops"),
        ("der forstmann pflegt den wald", "the forester is tending the forest"),
        ("die biologin studiert tiere", "the biologist is studying animals"),
        ("der chemiker führt experimente durch", "the chemist is conducting experiments"),
        ("die physikerin studiert die naturgesetze", "the physicist is studying the laws of nature"),
        ("der astronom beobachtet den himmel", "the astronomer is observing the sky"),
        ("die geologin studiert die erde", "the geologist is studying the earth"),
        ("der Psychologe behandelt patienten", "the psychologist is treating patients"),
        ("die Soziologin studiert gesellschaft", "the sociologist is studying society"),
        ("der Historiker erforscht die vergangenheit", "the historian is researching the past"),
        ("die Philosopherin denkt über leben", "the philosopher is thinking about life"),
        ("der Mathematiker löst probleme", "the mathematician is solving problems"),
        ("die Informatikerin entwickelt software", "the computer scientist is developing software"),
        ("der Linguist studiert sprachen", "the linguist is studying languages"),
        ("die Kunsthistorikerin erforscht kunst", "the art historian is researching art"),
        ("der Musikwissenschaftler studiert musik", "the musicologist is studying music"),
        ("die Literaturwissenschaftlerin analysiert texte", "the literary scholar is analyzing texts"),
        ("der Ökonom untersucht wirtschaft", "the economist is examining the economy"),
        ("die Politikwissenschaftlerin studiert politik", "the political scientist is studying politics"),
        ("der Rechtswissenschaftler studiert recht", "the legal scholar is studying law"),
        ("die Pädagogin forscht zu bildung", "the educational researcher is researching education"),
        ("der Mediziner erforscht krankheiten", "the medical researcher is researching diseases"),
        ("die Pharmazeutin entwickelt medikamente", "the pharmacologist is developing medicines"),
        ("der Ingenieur entwickelt technik", "the engineer is developing technology"),
        ("die Archäologin entdeckt antike funde", "the archaeologist is discovering ancient artifacts"),
        ("der Anthropologe studiert menschen", "the anthropologist is studying humans"),
        ("die Ethnologin erforscht kulturen", "the ethnologist is researching cultures"),
        ("der Astrophysiker studiert sterne", "the astrophysicist is studying stars"),
        ("die Biochemikerin untersucht moleküle", "the biochemist is examining molecules"),
        ("der Geograph studiert länder", "the geographer is studying countries"),
        ("die Meteorologin prognostiziert wetter", "the meteorologist is forecasting weather"),
        ("der Umweltwissenschaftler schützt natur", "the environmental scientist is protecting nature"),
        ("die Agrarwissenschaftlerin entwickelt landwirtschaft", "the agricultural scientist is developing agriculture"),
        ("der Nahrungsmittelwissenschaftler erforscht essen", "the food scientist is researching food"),
        ("die Forstwissenschaftlerin pflegt wälder", "the forestry scientist is tending forests"),
        ("der Ingenieur konstruiert maschinen", "the engineer is designing machines"),
        ("die Elektrotechnikerin entwickelt geräte", "the electrical engineer is developing devices"),
        ("der Maschinenbauingenieur baut motoren", "the mechanical engineer is building engines"),
        ("die Bauingenieurin plant brücken", "the civil engineer is planning bridges"),
        ("der Luft- und Raumfahrttechniker konstruiert raketen", "the aerospace engineer is designing rockets"),
        ("die水兵in segelt das schiff", "the sailor is sailing the ship"),
        ("der Pilot fliegt das helicopter", "the pilot is flying the helicopter"),
        ("die Astronautin lebt auf der iss", "the astronaut is living on the ISS"),
        ("der Taucher taucht in den ozean", "the diver is diving in the ocean"),
        ("die Bergsteigerin klettert den berg", "the mountaineer is climbing the mountain"),
        ("der Skifahrer fährt den pisten", "the skier is skiing down the slopes"),
        ("die Snowboarderin fährt den halfpipe", "the snowboarder is riding the halfpipe"),
        ("der Radfahrer fährt die straße", "the cyclist is riding the road"),
        ("die Marathonläuferin rennt die strecke", "the marathon runner is running the course"),
        ("der Schwimmer schwimmt im pool", "the swimmer is swimming in the pool"),
        ("die Tennisspielerin spielt das match", "the tennis player is playing the match"),
        ("der Fußballspieler trifft das tor", "the football player is scoring the goal"),
        ("die Basketballerin wirft den ball", "the basketball player is throwing the ball"),
        ("der Baseballspieler schlägt den ball", "the baseball player is hitting the ball"),
        ("die Volleyballerin setzt den ball", "the volleyball player is setting the ball"),
        ("der Handballspieler wirft den ball", "the handball player is throwing the ball"),
        ("die Hockeyspielerin schießt aufs tor", "the hockey player is shooting at the goal"),
        ("der Golfspieler schlägt den ball", "the golfer is hitting the ball"),
        ("die Bowlerin wirft den ball", "the bowler is rolling the ball"),
        ("der Boxer schlägt den gegner", "the boxer is hitting the opponent"),
        ("die Wrestlerin ringt mit der gegnerin", "the wrestler is wrestling with the opponent"),
        ("der Judo-Kämpfer wirft den gegner", "the judo fighter is throwing the opponent"),
        ("die Taekwondo-Kämpferin tritt den gegner", "the taekwondo fighter is kicking the opponent"),
        ("der Karate-Kämpfer schlägt mit der hand", "the karate fighter is striking with the hand"),
        ("die Kung-Fu-Kämpferin zeigt techniken", "the kung fu fighter is demonstrating techniques"),
        ("der Schwertkämpfer kämpft mit dem schwert", "the fencer is fighting with the sword"),
        ("die Bogenschützin schießt mit dem bogen", "the archer is shooting with the bow"),
        ("der Pistolenschütze schießt mit der pistole", "the pistol shooter is shooting with the pistol"),
        ("die Rifle-Schützin schießt mit dem gewehr", "the rifle shooter is shooting with the rifle"),
        ("der Darts-Spieler wirft die pfeile", "the darts player is throwing the darts"),
        ("die Billard-Spielerin spielt das game", "the billiards player is playing the game"),
        ("der Poker-Spieler blufft den gegner", "the poker player is bluffing the opponent"),
        ("die Bridge-Spielerin spielt die karte", "the bridge player is playing the card"),
        ("der Schachspieler zieht den bauern", "the chess player is moving the pawn"),
        ("die Go-Spielerin platziert den Stein", "the go player is placing the stone"),
        ("der Backgammon-Spieler würfelt den würfel", "the backgammon player is rolling the dice"),
        ("die Mensch-ärgere-dich-nicht-Spielerin zieht den stein", "the sorry player is moving the piece"),
        ("der Monopoly-Spieler kauft das haus", "the monopoly player is buying the house"),
        ("die Scrabble-Spielerin legt die buchstaben", "the scrabble player is placing the letters"),
        ("der Trivial Pursuit-Spieler beantwortet die frage", "the trivial pursuit player is answering the question"),
        ("die Pictionary-Spielerin malt das wort", "the pictionary player is drawing the word"),
        ("der Charades-Spieler pantomimiert das wort", "the charades player is pantomiming the word"),
        ("die Tabu-Spielerin gibt hinweise", "the taboo player is giving clues"),
        ("der Uno-Spieler legt die karte", "the uno player is playing the card"),
        ("die Skip-Bo-Spielerin legt die karten", "the skip-bo player is playing the cards"),
        ("der Phase-10-Spieler vervollständigt die phase", "the phase 10 player is completing the phase"),
        ("die Rummy-Spielerin sammelt die karten", "the rummy player is collecting the cards"),
        ("der Gin-Rummy-Spieler macht gin", "the gin rummy player is making gin"),
        ("die Canasta-Spielerin sammelt die paare", "the canasta player is collecting the pairs"),
        ("der Bridge-Spieler spielt die karte", "the bridge player is playing the card"),
        ("die Hearts-Spielerin spielt die karte", "the hearts player is playing the card"),
        ("der Spades-Spieler spielt die karte", "the spades player is playing the card"),
        ("die Euchre-Spielerin spielt die karte", "the euchre player is playing the card"),
        ("der Pinochle-Spieler spielt die karte", "the pinochle player is playing the card"),
        ("die Cribbage-Spielerin zählt die punkte", "the cribbage player is counting the points"),
        ("der Bezique-Spieler spielt die karte", "the bezique player is playing the card"),
        ("die Skat-Spielerin spielt die karte", "the skat player is playing the card"),
        ("der Doppelkopf-Spieler spielt die karte", "the Doppelkopf player is playing the card"),
        ("die Tarock-Spielerin spielt die karte", "the tarot player is playing the card"),
        ("der Blackjack-Spieler zieht eine karte", "the blackjack player is drawing a card"),
        ("die Roulette-Spielerin setzt auf die zahl", "the roulette player is betting on the number"),
        ("der Baccarat-Spieler setzt auf den banker", "the baccarat player is betting on the banker"),
        ("die Craps-Spielerin würfelt den würfel", "the craps player is rolling the dice"),
        ("der Slot-Maschine-Spieler drückt den knopf", "the slot machine player is pressing the button"),
        ("die Bingo-Spielerin markiert die zahlen", "the bingo player is marking the numbers"),
        ("der Keno-Spieler wählt die zahlen", "the keno player is choosing the numbers"),
        ("die Lotterie-Spielerin kauft ein ticket", "the lottery player is buying a ticket"),
        ("der Poker-Spieler setzt den Einsatz", "the poker player is placing the bet"),
        ("die Horse-Racing-Spielerin wetten auf das pferd", "the horse racing player is betting on the horse"),
        ("der Greyhound-Racing-Spieler wetten auf den hund", "the greyhound racing player is betting on the dog"),
        ("die Auto-Racing-Spielerin wetten auf das auto", "the auto racing player is betting on the car"),
        ("der Fußball-Wetter wetten auf das team", "the football bettor is betting on the team"),
        ("die Basketball-Wetter wetten auf den spieler", "the basketball bettor is betting on the player"),
        ("der Baseball-Wetter wetten auf das spiel", "the baseball bettor is betting on the game"),
        ("die Tennis-Wetter wetten auf den match", "the tennis bettor is betting on the match"),
        ("der Golf-Wetter wetten auf den turnier", "the golf bettor is betting on the tournament"),
        ("die Box-Wetter wetten auf den kampf", "the boxing bettor is betting on the fight"),
        ("der MMA-Wetter wetten auf den kampf", "the MMA bettor is betting on the fight"),
        ("die Wrestling-Wetter wetten auf den match", "the wrestling bettor is betting on the match"),
        ("der Cricket-Wetter wetten auf das match", "the cricket bettor is betting on the match"),
        ("die Rugby-Wetter wetten auf das match", "the rugby bettor is betting on the match"),
        ("der American-Football-Wetter wetten auf das spiel", "the American football bettor is betting on the game"),
        ("die Ice-Hockey-Wetter wetten auf das match", "the ice hockey bettor is betting on the match"),
        ("der Field-Hockey-Wetter wetten auf das match", "the field hockey bettor is betting on the match"),
        ("die Volleyball-Wetter wetten auf das match", "the volleyball bettor is betting on the match"),
        ("der Handball-Wetter wetten auf das match", "the handball bettor is betting on the match"),
        ("die Water-Polo-Wetter wetten auf das match", "the water polo bettor is betting on the match"),
        ("der Lacrosse-Wetter wetten auf das match", "the lacrosse bettor is betting on the match"),
        ("die Ultimate-Frisbee-Wetter wetten auf das match", "the ultimate frisbee bettor is betting on the match"),
        ("der Disc-Golf-Wetter wetten auf den turnier", "the disc golf bettor is betting on the tournament"),
        ("die Futsal-Wetter wetten auf das match", "the futsal bettor is betting on the match"),
        ("der Beach-Soccer-Wetter wetten auf das match", "the beach soccer bettor is betting on the match"),
        ("die Beach-Volleyball-Wetter wetten auf das match", "the beach volleyball bettor is betting on the match"),
        ("der Indoor-Soccer-Wetter wetten auf das match", "the indoor soccer bettor is betting on the match"),
        ("die Roller-Hockey-Wetter wetten auf das match", "the roller hockey bettor is betting on the match"),
        ("der Inline-Skating-Wetter wetten auf das race", "the inline skating bettor is betting on the race"),
        ("die BMX-Wetter wetten auf das race", "the BMX bettor is betting on the race"),
        ("der Mountain-Biking-Wetter wetten auf das race", "the mountain biking bettor is betting on the race"),
        ("die Road-Cycling-Wetter wetten auf das race", "the road cycling bettor is betting on the race"),
        ("der Track-Cycling-Wetter wetten auf das race", "the track cycling bettor is betting on the race"),
        ("die Triathlon-Wetter wetten auf das race", "the triathlon bettor is betting on the race"),
        ("der Ironman-Wetter wetten auf das race", "the Ironman bettor is betting on the race"),
        ("die Duathlon-Wetter wetten auf das race", "the duathlon bettor is betting on the race"),
        ("der Aquathlon-Wetter wetten auf das race", "the aquathlon bettor is betting on the race"),
        ("die Pentathlon-Wetter wetten auf das event", "the pentathlon bettor is betting on the event"),
        ("der Heptathlon-Wetter wetten auf das event", "the heptathlon bettor is betting on the event"),
        ("die Decathlon-Wetter wetten auf das event", "the decathlon bettor is betting on the event"),
        ("der Modern-Pentathlon-Wetter wetten auf das event", "the modern pentathlon bettor is betting on the event"),
        ("die Gymnastics-Wetter wetten auf die routine", "the gymnastics bettor is betting on the routine"),
        ("der Artistic-Gymnastics-Wetter wetten auf den athleten", "the artistic gymnastics bettor is betting on the athlete"),
        ("die Rhythmic-Gymnastics-Wetter wetten auf die routine", "the rhythmic gymnastics bettor is betting on the routine"),
        ("der Trampoline-Wetter wetten auf die routine", "the trampoline bettor is betting on the routine"),
        ("die Diving-Wetter wetten auf den dive", "the diving bettor is betting on the dive"),
        ("der Synchronized-Swimming-Wetter wetten auf die routine", "the synchronized swimming bettor is betting on the routine"),
        ("die Water-Polo-Wetter wetten auf das match", "the water polo bettor is betting on the match"),
        ("der Open-Water-Swimming-Wetter wetten auf das race", "the open water swimming bettor is betting on the race"),
        ("die Marathon-Swimming-Wetter wetten auf das race", "the marathon swimming bettor is betting on the race"),
        ("der Sailing-Wetter wetten auf das race", "the sailing bettor is betting on the race"),
        ("die Windsurfing-Wetter wetten auf das race", "the windsurfing bettor is betting on the race"),
        ("der Kitesurfing-Wetter wetten auf das race", "the kitesurfing bettor is betting on the race"),
        ("die Rowing-Wetter wetten auf das race", "the rowing bettor is betting on the race"),
        ("der Canoeing-Wetter wetten auf das race", "the canoeing bettor is betting on the race"),
        ("die Kayaking-Wetter wetten auf das race", "the kayaking bettor is betting on the race"),
        ("der Rafting-Wetter wetten auf das race", "the rafting bettor is betting on the race"),
        ("die Stand-Up-Paddleboarding-Wetter wetten auf das race", "the stand-up paddleboarding bettor is betting on the race"),
        ("der Surfing-Wetter wetten auf das wave", "the surfing bettor is betting on the wave"),
        ("die Bodyboarding-Wetter wetten auf das wave", "the bodyboarding bettor is betting on the wave"),
        ("der Skimboarding-Wetter wetten auf das wave", "the skimboarding bettor is betting on the wave"),
        ("die Wakeboarding-Wetter wetten auf die trick", "the wakeboarding bettor is betting on the trick"),
        ("der Water-Skiing-Wetter wetten auf die trick", "the water skiing bettor is betting on the trick"),
        ("die Jet-Skiing-Wetter wetten auf das race", "the jet skiing bettor is betting on the race"),
        ("der Snowboarding-Wetter wetten auf die trick", "the snowboarding bettor is betting on the trick"),
        ("die Skiing-Wetter wetten auf die piste", "the skiing bettor is betting on the slope"),
        ("der Cross-Country-Skiing-Wetter wetten auf das race", "the cross-country skiing bettor is betting on the race"),
        ("die Ski-Jumping-Wetter wetten auf den spring", "the ski jumping bettor is betting on the jump"),
        ("der Nordic-Combined-Wetter wetten auf das event", "the Nordic combined bettor is betting on the event"),
        ("die Bobsleigh-Wetter wetten auf das race", "the bobsleigh bettor is betting on the race"),
        ("der Skeleton-Wetter wetten auf das race", "the skeleton bettor is betting on the race"),
        ("die Luge-Wetter wetten auf das race", "the luge bettor is betting on the race"),
        ("der Curling-Wetter wetten auf das match", "the curling bettor is betting on the match"),
        ("die Ice-Skating-Wetter wetten auf die routine", "the ice skating bettor is betting on the routine"),
        ("der Figure-Skating-Wetter wetten auf die routine", "the figure skating bettor is betting on the routine"),
        ("die Speed-Skating-Wetter wetten auf das race", "the speed skating bettor is betting on the race"),
        ("der Short-Track-Speed-Skating-Wetter wetten auf das race", "the short-track speed skating bettor is betting on the race"),
        ("die Inline-Skating-Wetter wetten auf das race", "the inline skating bettor is betting on the race"),
        ("der Roller-Skating-Wetter wetten auf das race", "the roller skating bettor is betting on the race"),
        ("die Skateboarding-Wetter wetten auf die trick", "the skateboarding bettor is betting on the trick"),
        ("der Scooter-Wetter wetten auf die trick", "the scooter bettor is betting on the trick"),
        ("die BMX-Wetter wetten auf die trick", "the BMX bettor is betting on the trick"),
        ("der Mountain-Biking-Wetter wetten auf die trail", "the mountain biking bettor is betting on the trail"),
        ("die Road-Cycling-Wetter wetten auf das race", "the road cycling bettor is betting on the race"),
        ("der Track-Cycling-Wetter wetten auf das race", "the track cycling bettor is betting on the race"),
        ("die Triathlon-Wetter wetten auf das race", "the triathlon bettor is betting on the race"),
        ("der Ironman-Wetter wetten auf das race", "the Ironman bettor is betting on the race"),
        ("die Duathlon-Wetter wetten auf das race", "the duathlon bettor is betting on the race"),
        ("der Aquathlon-Wetter wetten auf das race", "the aquathlon bettor is betting on the race"),
        ("die Pentathlon-Wetter wetten auf das event", "the pentathlon bettor is betting on the event"),
        ("der Heptathlon-Wetter wetten auf das event", "the heptathlon bettor is betting on the event"),
        ("die Decathlon-Wetter wetten auf das event", "the decathlon bettor is betting on the event"),
        ("der Modern-Pentathlon-Wetter wetten auf das event", "the modern pentathlon bettor is betting on the event"),
        ("die Gymnastics-Wetter wetten auf die routine", "the gymnastics bettor is betting on the routine"),
        ("der Artistic-Gymnastics-Wetter wetten auf den athleten", "the artistic gymnastics bettor is betting on the athlete"),
        ("die Rhythmic-Gymnastics-Wetter wetten auf die routine", "the rhythmic gymnastics bettor is betting on the routine"),
        ("der Trampoline-Wetter wetten auf die routine", "the trampoline bettor is betting on the routine"),
        ("die Diving-Wetter wetten auf den dive", "the diving bettor is betting on the dive"),
        ("der Synchronized-Swimming-Wetter wetten auf die routine", "the synchronized swimming bettor is betting on the routine"),
        ("die Water-Polo-Wetter wetten auf das match", "the water polo bettor is betting on the match"),
        ("der Open-Water-Swimming-Wetter wetten auf das race", "the open water swimming bettor is betting on the race"),
        ("die Marathon-Swimming-Wetter wetten auf das race", "the marathon swimming bettor is betting on the race"),
        ("der Sailing-Wetter wetten auf das race", "the sailing bettor is betting on the race"),
        ("die Windsurfing-Wetter wetten auf das race", "the windsurfing bettor is betting on the race"),
        ("der Kitesurfing-Wetter wetten auf das race", "the kitesurfing bettor is betting on the race"),
        ("die Rowing-Wetter wetten auf das race", "the rowing bettor is betting on the race"),
        ("der Canoeing-Wetter wetten auf das race", "the canoeing bettor is betting on the race"),
        ("die Kayaking-Wetter wetten auf das race", "the kayaking bettor is betting on the race"),
        ("der Rafting-Wetter wetten auf das race", "the rafting bettor is betting on the race"),
        ("die Stand-Up-Paddleboarding-Wetter wetten auf das race", "the stand-up paddleboarding bettor is betting on the race"),
        ("der Surfing-Wetter wetten auf das wave", "the surfing bettor is betting on the wave"),
        ("die Bodyboarding-Wetter wetten auf das wave", "the bodyboarding bettor is betting on the wave"),
        ("der Skimboarding-Wetter wetten auf das wave", "the skimboarding bettor is betting on the wave"),
        ("die Wakeboarding-Wetter wetten auf die trick", "the wakeboarding bettor is betting on the trick"),
        ("der Water-Skiing-Wetter wetten auf die trick", "the water skiing bettor is betting on the trick"),
        ("die Jet-Skiing-Wetter wetten auf das race", "the jet skiing bettor is betting on the race"),
        ("der Snowboarding-Wetter wetten auf die trick", "the snowboarding bettor is betting on the trick"),
        ("die Skiing-Wetter wetten auf die piste", "the skiing bettor is betting on the slope"),
        ("der Cross-Country-Skiing-Wetter wetten auf das race", "the cross-country skiing bettor is betting on the race"),
        ("die Ski-Jumping-Wetter wetten auf den spring", "the ski jumping bettor is betting on the jump"),
        ("der Nordic-Combined-Wetter wetten auf das event", "the Nordic combined bettor is betting on the event"),
        ("die Bobsleigh-Wetter wetten auf das race", "the bobsleigh bettor is betting on the race"),
        ("der Skeleton-Wetter wetten auf das race", "the skeleton bettor is betting on the race"),
        ("die Luge-Wetter wetten auf das race", "the luge bettor is betting on the race"),
        ("der Curling-Wetter wetten auf das match", "the curling bettor is betting on the match"),
        ("die Ice-Skating-Wetter wetten auf die routine", "the ice skating bettor is betting on the routine"),
        ("der Figure-Skating-Wetter wetten auf die routine", "the figure skating bettor is betting on the routine"),
        ("die Speed-Skating-Wetter wetten auf das race", "the speed skating bettor is betting on the race"),
        ("der Short-Track-Speed-Skating-Wetter wetten auf das race", "the short-track speed skating bettor is betting on the race"),
        # 继续扩展数据
        ("der Wintersportler trainiert für die olympiade", "the winter athlete is training for the Olympics"),
        ("die Sommersportlerin nimmt am marathon teil", "the summer athlete is participating in the marathon"),
        ("der Olympiasieger bekommt eine goldmedaille", "the Olympic champion gets a gold medal"),
        ("die Weltmeisterschaft findet in deutschland statt", "the World Championship is held in Germany"),
        ("der Nationalspieler trägt das landesflagge", "the national player wears the country's flag"),
        ("die Fanclubmitglieder cheeren das team an", "the fan club members cheer for the team"),
        ("der Trainer gibt taktische anweisungen", "the coach gives tactical instructions"),
        ("die Physiotherapeutin behandelt die verletzung", "the physiotherapist treats the injury"),
        ("der Sportarzt untersucht den sportler", "the sports doctor examines the athlete"),
        ("die Sportpsychologin berät den spieler", "the sports psychologist advises the player"),
        ("der Sportjournalist berichtet über das spiel", "the sports journalist reports on the game"),
        ("die Sportfotografin nimmt actionbilder auf", "the sports photographer takes action photos"),
        ("der Sportkommentator kommentiert das match", "the sports commentator comments on the match"),
        ("die Sportreporterin interviewt den sieger", "the sports reporter interviews the winner"),
        ("der Sportmanager verwaltet das team", "the sports manager manages the team"),
        ("die Sportagentin verhandelt vertrags", "the sports agent negotiates contracts"),
        ("der Sponsorenvertreter unterstützt das team", "the sponsor representative supports the team"),
        ("die Stadionbetreiber verwaltet die arena", "the stadium operator manages the arena"),
        ("der Ticketverkäufer verkauft eintickets", "the ticket seller sells tickets"),
        ("die Security-Mitarbeiterin sichert das stadion", "the security employee secures the stadium"),
        ("der Catering-Mitarbeiter serviert essen", "the catering employee serves food"),
        ("die Stadionpflegerin pflegt die rasen", "the stadium groundskeeper maintains the lawn"),
        ("der Technik-Mitarbeiter betreibt das scoreboard", "the technical employee operates the scoreboard"),
        ("die Mediensprecherin gibt pressemitteilungen heraus", "the media spokesperson issues press releases"),
        ("der Marketingmanager plant werbeaktionen", "the marketing manager plans advertising campaigns"),
        ("die Eventmanagerin organisiert turniere", "the event manager organizes tournaments"),
        ("der Logistikmanager koordiniert den transport", "the logistics manager coordinates transportation"),
        ("die Finanzerin verwaltet das budget", "the financial manager manages the budget"),
        ("der Rechtsexperte prüft vertrags", "the legal expert reviews contracts"),
        ("die PR-Mitarbeiterin pflegt die öffentliche stellung", "the PR employee maintains public image"),
        ("der IT-Mitarbeiter verwaltet die daten", "the IT employee manages data"),
        ("die HR-Mitarbeiterin rekrutiert personal", "the HR employee recruits staff"),
        ("der Facility-Manager verwaltet die einrichtungen", "the facility manager manages facilities"),
        ("die Nachhaltigkeitsbeauftragte fördert umweltfreundliche maßnahmen", "the sustainability officer promotes environmentally friendly measures"),
        ("der Innovationsmanager entwickelt neue technologie", "the innovation manager develops new technology"),
        ("die Forschungsmitarbeiterin erforscht trainingsmethoden", "the research employee researches training methods"),
        ("der Datenanalyst analysiert performance-daten", "the data analyst analyzes performance data"),
        ("die Kundenservicemitarbeiterin hilft den fans", "the customer service employee helps fans"),
        ("der Merchandising-Manager verkauft teamartikel", "the merchandising manager sells team merchandise"),
        ("die Social-Media-Managerin betreibt soziale netzwerke", "the social media manager operates social networks"),
        ("der Content-Creator erstellt marketing-inhalte", "the content creator creates marketing content"),
        ("die Grafikdesignerin erstellt logos und posters", "the graphic designer creates logos and posters"),
        ("der Videoproduzent erstellt promotional-videos", "the video producer creates promotional videos"),
        ("die Werbeagentin plant werbekampagnen", "the advertising agent plans advertising campaigns"),
        ("der Marktforscher analysiert markttrends", "the market researcher analyzes market trends"),
        ("die Eventplanerin organisiert fan-events", "the event planner organizes fan events"),
        ("der Sponsoring-Berater berät über partnerships", "the sponsorship consultant advises on partnerships"),
        ("die Produktmanagerin entwickelt neue produkte", "the product manager develops new products"),
        ("der Vertriebsmanager verwaltet vertriebskanäle", "the sales manager manages sales channels"),
        ("die Kundin kauft ein ticket", "the customer buys a ticket"),
        ("der Fan trägt ein teamtrikot", "the fan wears a team jersey"),
        ("die Supporterin bringt ein banner mit", "the supporter brings a banner"),
        ("der Besucher besucht das stadion", "the visitor visits the stadium"),
        ("die Zuschauerin genießt das spiel", "the spectator enjoys the game"),
        ("der Familienvater bringt seine kinder mit", "the family father brings his children"),
        ("die Mutter schaut das spiel mit ihren kindern an", "the mother watches the game with her children"),
        ("der Jugendliche trifft sich mit freunden", "the teenager meets with friends"),
        ("die ältere Dame genießt den sonnenschein", "the elderly lady enjoys the sunshine"),
        ("der Rentner spricht über alte zeiten", "the retiree talks about old times"),
        ("die Studentin studiert während des spiels", "the student studies during the game"),
        ("der Geschäftsleute trifft sich zu einem meeting", "the business people meet for a meeting"),
        ("die Touristin besucht das stadion als touristattraktion", "the tourist visits the stadium as a tourist attraction"),
        ("der Ausländer lernt die lokale kultur kennen", "the foreigner learns about the local culture"),
        ("die Journalistin recherchiert für einen artikel", "the journalist researches for an article"),
        ("der Fotograf nimmt landscape-fotos", "the photographer takes landscape photos"),
        ("die Bloggerin schreibt einen blog-post", "the blogger writes a blog post"),
        ("der Influencer teilt sein erlebnis", "the influencer shares his experience"),
        ("die Lehrerin bringt ihre klasse mit", "the teacher brings her class"),
        ("der Schüler lernt über fair play", "the student learns about fair play"),
        ("die Kindergärtnerin organisiert einen ausflug", "the kindergarten teacher organizes a trip"),
        ("der Sportlehrer zeigt bewegungen", "the physical education teacher demonstrates movements"),
        ("die Therapeutin verwendet sport als therapie", "the therapist uses sports as therapy"),
        ("der Physiotherapeut behandelt muskelschmerzen", "the physiotherapist treats muscle pain"),
        ("die Ernährungsberaterin gibt diettipps", "the nutrition consultant gives diet tips"),
        ("der Trainingsplaner erstellt trainingspläne", "the training planner creates training plans"),
        ("die Rehabilitationstherapeutin hilft bei der Genesung", "the rehabilitation therapist helps with recovery"),
        ("der Sportwissenschaftler forscht zu leistungssteigerung", "the sports scientist researches performance enhancement"),
        ("die Medizinische Fachangestellte assistiert dem arzt", "the medical assistant assists the doctor"),
        ("der Pharmazeut berät über medikamente", "the pharmacist advises on medications"),
        ("die Krankenschwester pflegt den patienten", "the nurse cares for the patient"),
        ("der Anästhesist verwaltet betäubung", "the anesthesiologist administers anesthesia"),
        ("die Chirurgin durchführt eine operation", "the surgeon performs an operation"),
        ("der Radiologe interpretiert bildgebung", "the radiologist interprets imaging"),
        ("die Pathologin untersucht Proben", "the pathologist examines samples"),
        ("der Psychiater diagnostiziert psychische erkrankungen", "the psychiatrist diagnoses mental disorders"),
        ("die Psychologin betreut patienten", "the psychologist treats patients"),
        ("der Neurologe behandelt neurologische erkrankungen", "the neurologist treats neurological disorders"),
        ("die Kardiologin behandelt herzerkrankungen", "the cardiologist treats heart diseases"),
        ("der Onkologe behandelt krebs", "the oncologist treats cancer"),
        ("die Endokrinologin behandelt hormonstörungen", "the endocrinologist treats hormonal disorders"),
        ("der Gastroenterologe behandelt magen-darm-erkrankungen", "the gastroenterologist treats gastrointestinal diseases"),
        ("die Nephrologin behandelt nierenkrankheiten", "the nephrologist treats kidney diseases"),
        ("der Pulmologe behandelt lungenkrankheiten", "the pulmonologist treats lung diseases"),
        ("die Rheumatologin behandelt rheumatische erkrankungen", "the rheumatologist treats rheumatic diseases"),
        ("der Dermatologe behandelt hautkrankheiten", "the dermatologist treats skin diseases"),
        ("die Urologin behandelt harnwegserkrankungen", "the urologist treats urinary tract diseases"),
        ("der Gynäkologe behandelt frauenkrankheiten", "the gynecologist treats women's diseases"),
        ("die Pädiatin behandelt kinderkrankheiten", "the pediatrician treats children's diseases"),
        ("der Geriatriker behandelt alterskrankheiten", "the geriatrician treats age-related diseases"),
        ("die Allgemeinmedizinerin behandelt hausärztliche leiden", "the general practitioner treats general medical conditions"),
        ("der Notarzt behandelt notfälle", "the emergency doctor treats emergencies"),
        ("die Rettungssanitäterin bringt den patienten ins krankenhaus", "the paramedic brings the patient to the hospital"),
        ("der Krankenwagenfahrer fährt zum notfallort", "the ambulance driver drives to the emergency location"),
        ("die Notaufnahmeärztin behandelt notfälle", "the emergency room doctor treats emergencies"),
        ("der Intensivmediziner betreut schwere patienten", "the intensivist treats critically ill patients"),
        ("die Palliativmedizinerin betreut sterbende patienten", "the palliative care doctor treats terminally ill patients"),
        ("der Rehabilitationarzt hilft bei der genesung", "the rehabilitation doctor helps with recovery"),
        ("die Sportmedizinerin behandelt sportverletzungen", "the sports medicine doctor treats sports injuries"),
        ("der Traumatologe behandelt verletzungen", "the trauma surgeon treats injuries"),
        ("die Orthopädin behandelt gelenk- und knochenerkrankungen", "the orthopedist treats joint and bone diseases"),
        ("der Neurochirurg operiert am gehirn", "the neurosurgeon operates on the brain"),
        ("die Herzchirurgin operiert am herz", "the heart surgeon operates on the heart"),
        ("der Gefäßchirurg operiert an blutgefäßen", "the vascular surgeon operates on blood vessels"),
        ("die Plastische Chirurgin durchführt ästhetische operationen", "the plastic surgeon performs aesthetic surgeries"),
        ("der Mund-Kiefer-Gesichts-Chirurg operiert im mundbereich", "the oral and maxillofacial surgeon operates in the oral area"),
        ("die Augenärztin behandelt augenkrankheiten", "the ophthalmologist treats eye diseases"),
        ("der Hals-Nasen-Ohren-Arzt behandelt hno-erkrankungen", "the ear, nose, and throat doctor treats ENT diseases"),
        ("die Zahnärztin behandelt zahnkrankheiten", "the dentist treats dental diseases"),
        ("der Kieferorthopäde korrigiert kieferschäden", "the orthodontist corrects jaw defects"),
        ("die Prothetikerin fertigt zahnprothesen an", "the prosthetist makes dental prostheses"),
        ("der Hygienist reinigt zähne", "the hygienist cleans teeth"),
        ("die Laboratoriumsmitarbeiterin analysiert proben", "the laboratory employee analyzes samples"),
        ("der Radiologietechniker führt bildgebung durch", "the radiology technician performs imaging"),
        ("die Sonografin führt ultraschalluntersuchungen durch", "the sonographer performs ultrasound examinations"),
        ("der EKG-Techniker führt ekg-untersuchungen durch", "the EKG technician performs EKG examinations"),
        ("die Blutentnahmeschwester nimmt blutproben", "the phlebotomist takes blood samples"),
        ("der Physiotherapeut führt physikalische therapie durch", "the physiotherapist performs physical therapy"),
        ("die Ergotherapeutin hilft bei der wiedererlangung von fähigkeiten", "the occupational therapist helps with regaining skills"),
        ("der Logopäde behandelt sprachstörungen", "the speech therapist treats speech disorders"),
        ("die Psychotherapeutin behandelt psychische probleme", "the psychotherapist treats mental problems"),
        ("der Sozialarbeiter hilft bei sozialen problemen", "the social worker helps with social problems"),
        ("die Pflegekraft pflegt kranke und alte menschen", "the caregiver cares for sick and elderly people"),
        ("der Hospizpfleger betreut sterbende patienten", "the hospice caregiver cares for terminally ill patients"),
        ("die Altenpflegerin pflegt ältere menschen", "the elderly caregiver cares for elderly people"),
        ("der Kindergärtner betreut kleine kinder", "the kindergarten teacher cares for small children"),
        ("die Lehrerin unterrichtet schüler", "the teacher teaches students"),
        ("der Professor lehrt an der universität", "the professor teaches at the university"),
        ("die Dozentin hält vorlesungen", "the lecturer gives lectures"),
        ("der Tutor betreut studenten", "the tutor supervises students"),
        ("die Studienberaterin berät studenten", "the study advisor advises students"),
        ("der Bildungsmanager verwaltet bildungsprogramme", "the education manager manages education programs"),
        ("die Schulpsychologin berät schüler", "the school psychologist advises students"),
        ("der Sonderpädagoge betreut behinderte schüler", "the special education teacher cares for disabled students"),
        ("die Sprachlehrerin unterrichtet fremdsprachen", "the language teacher teaches foreign languages"),
        ("der Mathematiklehrer unterrichtet mathematik", "the math teacher teaches math"),
        ("die Naturwissenschaftlerin unterrichtet biologie", "the science teacher teaches biology"),
        ("der Geschichtslehrer unterrichtet geschichte", "the history teacher teaches history"),
        ("die Kunstlehrerin unterrichtet kunst", "the art teacher teaches art"),
        ("der Musiklehrer unterrichtet musik", "the music teacher teaches music"),
        ("die Sportlehrerin unterrichtet sport", "the physical education teacher teaches sports"),
        ("der Informatiklehrer unterrichtet informatik", "the computer science teacher teaches computer science"),
        ("die Philosophielehrerin unterrichtet philosophie", "the philosophy teacher teaches philosophy"),
        ("der Rechtslehrer unterrichtet recht", "the law teacher teaches law"),
        ("die Wirtschaftlehrerin unterrichtet wirtschaft", "the economics teacher teaches economics"),
        ("der Politiklehrer unterrichtet politik", "the politics teacher teaches politics"),
        ("die Literaturlehrerin unterrichtet literatur", "the literature teacher teaches literature"),
        ("der Linguist unterrichtet sprachwissenschaft", "the linguist teaches linguistics"),
        ("die Psychologin unterrichtet psychologie", "the psychologist teaches psychology"),
        ("der Soziologe unterrichtet soziologie", "the sociologist teaches sociology"),
        ("die Anthropologin unterrichtet anthropologie", "the anthropologist teaches anthropology"),
        ("der Geschichtswissenschaftler unterrichtet geschichtswissenschaft", "the historian teaches history"),
        ("die Philosophenin unterrichtet philosophie", "the philosopher teaches philosophy"),
        ("der Mathematiker unterrichtet mathematik", "the mathematician teaches math"),
        ("die Naturwissenschaftlerin unterrichtet naturwissenschaften", "the scientist teaches natural sciences"),
        ("der Ingenieur unterrichtet ingenieurwissenschaften", "the engineer teaches engineering"),
        ("die Medizinlerin unterrichtet medizin", "the doctor teaches medicine"),
        ("der Jurist unterrichtet recht", "the lawyer teaches law"),
        ("die Wirtschaftswissenschaftlerin unterrichtet wirtschaftswissenschaften", "the economist teaches economics"),
        ("der Politikwissenschaftler unterrichtet politikwissenschaft", "the political scientist teaches political science"),
        ("die Pädagogin unterrichtet pädagogik", "the educator teaches pedagogy"),
        ("der Theologe unterrichtet theologie", "the theologian teaches theology"),
        ("die Kunsthistorikerin unterrichtet kunstgeschichte", "the art historian teaches art history"),
        ("der Musikwissenschaftler unterrichtet musikwissenschaft", "the musicologist teaches musicology"),
        ("die Literaturwissenschaftlerin unterrichtet literaturwissenschaft", "the literary scholar teaches literary studies"),
        ("der Medienwissenschaftler unterrichtet medienwissenschaft", "the media scholar teaches media studies"),
        ("die Kommunikationswissenschaftlerin unterrichtet kommunikationswissenschaft", "the communication scholar teaches communication studies"),
        ("der Psychologe unterrichtet psychologie", "the psychologist teaches psychology"),
        ("die Soziologin unterrichtet soziologie", "the sociologist teaches sociology"),
        ("der Anthropologe unterrichtet anthropologie", "the anthropologist teaches anthropology"),
        ("die Geschichtswissenschaftlerin unterrichtet geschichtswissenschaft", "the historian teaches history"),
        ("der Philosophen unterrichtet philosophie", "the philosopher teaches philosophy"),
        ("die Mathematikerin unterrichtet mathematik", "the mathematician teaches math"),
        ("der Naturwissenschaftler unterrichtet naturwissenschaften", "the scientist teaches natural sciences"),
        ("die Ingenieurin unterrichtet ingenieurwissenschaften", "the engineer teaches engineering"),
        ("der Mediziner unterrichtet medizin", "the doctor teaches medicine"),
        ("die Juristin unterrichtet recht", "the lawyer teaches law"),
        ("der Wirtschaftswissenschaftler unterrichtet wirtschaftswissenschaften", "the economist teaches economics"),
        ("die Politikwissenschaftlerin unterrichtet politikwissenschaft", "the political scientist teaches political science"),
        ("der Pädagoge unterrichtet pädagogik", "the educator teaches pedagogy"),
        ("die Theologin unterrichtet theologie", "the theologian teaches theology"),
        ("der Kunsthistoriker unterrichtet kunstgeschichte", "the art historian teaches art history"),
        ("die Musikwissenschaftlerin unterrichtet musikwissenschaft", "the musicologist teaches musicology"),
        ("der Literaturwissenschaftler unterrichtet literaturwissenschaft", "the literary scholar teaches literary studies"),
        ("die Medienwissenschaftlerin unterrichtet medienwissenschaft", "the media scholar teaches media studies"),
        ("der Kommunikationswissenschaftler unterrichtet kommunikationswissenschaft", "the communication scholar teaches communication studies")
        # 扩展数据结束
    ]
    
    # 预处理数据
    src_sentences = []
    tgt_sentences = []
    
    for de, en in de_en_pairs:
        src_sentences.append(preprocess(de))
        tgt_sentences.append(preprocess(en))
    
    return src_sentences, tgt_sentences

# 训练函数
def train_model():
    # 准备数据
    src_sentences, tgt_sentences = prepare_sample_data()
    
    # 构建词汇表
    src_vocab = Vocabulary()
    tgt_vocab = Vocabulary()
    
    src_vocab.build_vocab(src_sentences)
    tgt_vocab.build_vocab(tgt_sentences)
    
    print(f"源语言词汇表大小: {src_vocab.size}")
    print(f"目标语言词汇表大小: {tgt_vocab.size}")
    
    # 创建数据集和数据加载器
    dataset = TranslationDataset(src_sentences, tgt_sentences, src_vocab.word2idx, tgt_vocab.word2idx)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=pad_sequences)
    
    # 初始化模型
    model = TransformerModel(src_vocab.size, tgt_vocab.size)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # 忽略padding token
    optimizer = optim.Adam(model.parameters(), lr=0.0001)
    
    # 训练参数
    num_epochs = 500
    
    # 训练循环
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        
        for src, tgt in dataloader:
            src = src.to(device)
            tgt = tgt.to(device)
            
            # 前向传播
            output = model(src, tgt[:, :-1])  # 目标输入不包含最后一个token
            
            # 计算损失，确保目标张量是整数类型
            loss = criterion(output.reshape(-1, tgt_vocab.size), tgt[:, 1:].reshape(-1).long())  # 目标标签从第二个token开始
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        # 打印损失
        if (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch+1}, Loss: {total_loss/len(dataloader):.4f}")
    
    # 保存模型
    os.makedirs('checkpoints_train', exist_ok=True)
    torch.save({
        'model': model.state_dict(),
        'src_vocab': src_vocab.word2idx,
        'tgt_vocab': tgt_vocab.word2idx
    }, 'checkpoints_train/best_model.pt')
    
    print("模型训练完成并保存！")
    
    return model, src_vocab, tgt_vocab

# 翻译函数
def translate_sentence(model, sentence, src_vocab, tgt_vocab):
    model.eval()
    device = next(model.parameters()).device
    
    # 预处理输入句子
    sentence = preprocess(sentence)
    
    # 转换为索引
    src_indices = [src_vocab.get(word, src_vocab['<unk>']) for word in sentence.split()]
    src_indices = [src_vocab['<bos>']] + src_indices + [src_vocab['<eos>']]
    src_tensor = torch.tensor(src_indices).unsqueeze(0).to(device)
    
    # 生成翻译
    tgt_indices = [tgt_vocab['<bos>']]
    
    for _ in range(50):  # 最大长度限制
        tgt_tensor = torch.tensor(tgt_indices).unsqueeze(0).to(device)
        output = model(src_tensor, tgt_tensor)
        next_token = output[:, -1, :].argmax(dim=-1).item()
        tgt_indices.append(next_token)
        
        if next_token == tgt_vocab['<eos>']:
            break
    
    # 转换为单词
    tgt_words = [list(tgt_vocab.keys())[list(tgt_vocab.values()).index(idx)] for idx in tgt_indices[1:-1]]
    return ' '.join(tgt_words)

if __name__ == "__main__":
    # 训练模型
    model, src_vocab, tgt_vocab = train_model()
    
    # 测试翻译
    test_sentences = [
        "hallo welt",
        "ich liebe dich",
        "der frühe vogel fängt den wurm",
        "the best way to predict the future is to create it"
    ]
    
    print("\n测试翻译结果：")
    for sentence in test_sentences:
        translation = translate_sentence(model, sentence, src_vocab.word2idx, tgt_vocab.word2idx)
        print(f"输入: {sentence}")
        print(f"输出: {translation}")
        print()