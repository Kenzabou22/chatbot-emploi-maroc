import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;
import 'package:shared_preferences/shared_preferences.dart';

void main() => runApp(const EmploiApp());

class EmploiApp extends StatelessWidget {
  const EmploiApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Emploi Maroc',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorSchemeSeed: const Color(0xFF006233),
        useMaterial3: true,
      ),
      home: const ChatPage(),
    );
  }
}

class Source {
  final int id;
  final String source;
  final int page;
  final String extrait;

  Source({
    required this.id,
    required this.source,
    required this.page,
    required this.extrait,
  });

  factory Source.fromJson(Map<String, dynamic> j) => Source(
        id: j['id'] ?? 0,
        source: j['source'] ?? '',
        page: j['page'] ?? 0,
        extrait: j['extrait'] ?? '',
      );
}

class Msg {
  final String role; // 'user' ou 'assistant'
  final String text;
  final List<Source> sources;
  final bool isError;

  Msg({
    required this.role,
    required this.text,
    this.sources = const [],
    this.isError = false,
  });
}

TextDirection _direction(String s) =>
    RegExp(r'[؀-ۿ]').hasMatch(s) ? TextDirection.rtl : TextDirection.ltr;

class ChatPage extends StatefulWidget {
  const ChatPage({super.key});

  @override
  State<ChatPage> createState() => _ChatPageState();
}

class _ChatPageState extends State<ChatPage> {
  final _controller = TextEditingController();
  final _scroll = ScrollController();
  final List<Msg> _messages = [];
  bool _loading = false;

  // 10.0.2.2 = ton PC vu depuis l'émulateur Android.
  // Sur un vrai téléphone : http://IP_DE_TON_PC:8000 (même Wi-Fi).
  String _serverUrl = 'http://10.0.2.2:8000';

  static const _suggestions = [
    'Quel est le dernier taux de chômage au Maroc ?',
    'Chômage des jeunes diplômés',
    'Chômage urbain vs rural',
    'ما هو معدل البطالة في المغرب؟',
  ];

  @override
  void initState() {
    super.initState();
    _loadUrl();
  }

  Future<void> _loadUrl() async {
    final prefs = await SharedPreferences.getInstance();
    final saved = prefs.getString('server_url');
    if (saved != null && mounted) setState(() => _serverUrl = saved);
  }

  Future<void> _openSettings() async {
    final field = TextEditingController(text: _serverUrl);
    final result = await showDialog<String>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Adresse du serveur'),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            TextField(
              controller: field,
              keyboardType: TextInputType.url,
              decoration: const InputDecoration(hintText: 'http://192.168.1.10:8000'),
            ),
            const SizedBox(height: 12),
            const Text(
              'Émulateur Android : http://10.0.2.2:8000\n'
              'Téléphone réel : http://IP_DU_PC:8000 (même Wi-Fi)',
              style: TextStyle(fontSize: 12),
            ),
          ],
        ),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx), child: const Text('Annuler')),
          FilledButton(
            onPressed: () => Navigator.pop(ctx, field.text.trim()),
            child: const Text('Enregistrer'),
          ),
        ],
      ),
    );
    if (result != null && result.isNotEmpty) {
      final url = result.endsWith('/') ? result.substring(0, result.length - 1) : result;
      final prefs = await SharedPreferences.getInstance();
      await prefs.setString('server_url', url);
      setState(() => _serverUrl = url);
    }
  }

  void _scrollDown() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_scroll.hasClients) {
        _scroll.animateTo(
          _scroll.position.maxScrollExtent,
          duration: const Duration(milliseconds: 250),
          curve: Curves.easeOut,
        );
      }
    });
  }

  Future<void> _send(String text) async {
    final question = text.trim();
    if (question.length < 2 || _loading) return;

    final past = _messages.where((m) => !m.isError).toList();
    final recent = past.length > 6 ? past.sublist(past.length - 6) : past;

    setState(() {
      _messages.add(Msg(role: 'user', text: question));
      _loading = true;
      _controller.clear();
    });
    _scrollDown();

    try {
      final res = await http
          .post(
            Uri.parse('$_serverUrl/chat'),
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode({
              'question': question,
              'history': recent.map((m) => {'role': m.role, 'content': m.text}).toList(),
            }),
          )
          .timeout(const Duration(seconds: 120));

      final data = jsonDecode(utf8.decode(res.bodyBytes));
      if (res.statusCode != 200) {
        throw Exception(data['detail'] ?? 'Erreur ${res.statusCode}');
      }
      final sources = (data['sources'] as List)
          .map((s) => Source.fromJson(s as Map<String, dynamic>))
          .toList();
      setState(() => _messages.add(Msg(
            role: 'assistant',
            text: data['answer'] as String,
            sources: sources,
          )));
    } catch (e) {
      setState(() => _messages.add(Msg(
            role: 'assistant',
            text: 'Erreur : $e\n\nVérifie que le serveur tourne et que son adresse est correcte (icône ⚙).',
            isError: true,
          )));
    } finally {
      setState(() => _loading = false);
      _scrollDown();
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Emploi & Chômage - Maroc'),
        actions: [
          IconButton(
            tooltip: 'Nouvelle conversation',
            icon: const Icon(Icons.delete_outline),
            onPressed: () => setState(_messages.clear),
          ),
          IconButton(
            tooltip: 'Serveur',
            icon: const Icon(Icons.settings),
            onPressed: _openSettings,
          ),
        ],
      ),
      body: Column(
        children: [
          Expanded(child: _messages.isEmpty ? _buildEmpty() : _buildList()),
          if (_loading) const LinearProgressIndicator(),
          _buildInput(),
        ],
      ),
    );
  }

  Widget _buildEmpty() {
    return Center(
      child: SingleChildScrollView(
        padding: const EdgeInsets.all(24),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(Icons.query_stats, size: 64, color: Theme.of(context).colorScheme.primary),
            const SizedBox(height: 12),
            Text(
              'Pose-moi une question sur l\'emploi\net le chômage au Maroc',
              textAlign: TextAlign.center,
              style: Theme.of(context).textTheme.titleMedium,
            ),
            const SizedBox(height: 20),
            Wrap(
              spacing: 8,
              runSpacing: 8,
              alignment: WrapAlignment.center,
              children: _suggestions
                  .map((s) => ActionChip(label: Text(s), onPressed: () => _send(s)))
                  .toList(),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildList() {
    return ListView.builder(
      controller: _scroll,
      padding: const EdgeInsets.all(12),
      itemCount: _messages.length,
      itemBuilder: (_, i) => _Bubble(msg: _messages[i]),
    );
  }

  Widget _buildInput() {
    return SafeArea(
      child: Padding(
        padding: const EdgeInsets.fromLTRB(12, 6, 12, 8),
        child: Row(
          children: [
            Expanded(
              child: TextField(
                controller: _controller,
                minLines: 1,
                maxLines: 4,
                textInputAction: TextInputAction.send,
                onSubmitted: _send,
                decoration: InputDecoration(
                  hintText: 'Votre question...',
                  filled: true,
                  contentPadding: const EdgeInsets.symmetric(horizontal: 16, vertical: 10),
                  border: OutlineInputBorder(
                    borderRadius: BorderRadius.circular(24),
                    borderSide: BorderSide.none,
                  ),
                ),
              ),
            ),
            const SizedBox(width: 8),
            IconButton.filled(
              onPressed: _loading ? null : () => _send(_controller.text),
              icon: const Icon(Icons.send),
            ),
          ],
        ),
      ),
    );
  }
}

class _Bubble extends StatelessWidget {
  final Msg msg;
  const _Bubble({required this.msg});

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final isUser = msg.role == 'user';
    final bg = isUser
        ? scheme.primaryContainer
        : msg.isError
            ? scheme.errorContainer
            : scheme.surfaceContainerHighest;

    return Align(
      alignment: isUser ? Alignment.centerRight : Alignment.centerLeft,
      child: Container(
        margin: const EdgeInsets.symmetric(vertical: 4),
        padding: const EdgeInsets.all(12),
        constraints: BoxConstraints(maxWidth: MediaQuery.of(context).size.width * 0.86),
        decoration: BoxDecoration(color: bg, borderRadius: BorderRadius.circular(16)),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            SelectableText(msg.text, textDirection: _direction(msg.text)),
            if (msg.sources.isNotEmpty)
              // Material transparent : évite l'avertissement « ListTile background color or ink splashes may be invisible »
              Material(
                type: MaterialType.transparency,
                child: Theme(
                data: Theme.of(context).copyWith(dividerColor: Colors.transparent),
                child: ExpansionTile(
                  tilePadding: EdgeInsets.zero,
                  childrenPadding: EdgeInsets.zero,
                  dense: true,
                  title: Text(
                    'Sources (${msg.sources.length})',
                    style: const TextStyle(fontSize: 13, fontWeight: FontWeight.w600),
                  ),
                  children: msg.sources
                      .map((s) => Padding(
                            padding: const EdgeInsets.only(bottom: 8),
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Text(
                                  '[S${s.id}] ${s.source}${s.page > 0 ? ' - p.${s.page}' : ''}',
                                  style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w600),
                                ),
                                Text(
                                  s.extrait,
                                  maxLines: 3,
                                  overflow: TextOverflow.ellipsis,
                                  style: const TextStyle(fontSize: 11),
                                ),
                              ],
                            ),
                          ))
                      .toList(),
                ),
                ),
              ),
          ],
        ),
      ),
    );
  }
}