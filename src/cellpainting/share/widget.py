"""The comment widget and the navigation drawer injected into every HTML page at serve time.

Reports are generated elsewhere and stay untouched on disk: the server adds
one style and one script before ``</body>`` when it sends a page. The script
gives headings, tables, figures and cards a comment button, keyed by what the
element says (heading text, image file name, table caption) rather than by its
position, so a thread finds its element again after a re-run.

In pin mode a click anywhere drops a numbered pin: the click is resolved to
the nearest keyed element (a table row, an image, a card, or the section a
heading opens) and stored as fractions of that element's box, so the pin stays
on its spot on any screen width and when content above it changes.

All comment content is rendered through ``textContent``; the script never
builds HTML from it.
"""

from __future__ import annotations

import json
import re
from typing import Any

from cellpainting.reporting.branding import masthead
from cellpainting.share.comments import KINDS, MAX_AUTHOR_LENGTH, MAX_TEXT_LENGTH
from cellpainting.share.navigation import drawer_markup

BODY_END = "</body>"
BODY_START = re.compile(r"<body[^>]*>", re.IGNORECASE)
# why: "<head" alone would also match the "<header" of the masthead
HEAD_START = re.compile(r"<head(\s[^>]*)?>", re.IGNORECASE)
MASTHEAD_MARK = "masthead"
VIEWPORT_MARK = re.compile(r"<meta[^>]+name=[\"']?viewport", re.IGNORECASE)
VIEWPORT = "<meta name='viewport' content='width=device-width, initial-scale=1'>"
# why: hand-written pages under runs/ carry no stylesheet of ours, so the header
# they get at serve time has to bring its own layout.
MASTHEAD_STYLE = (
    "<style>.masthead{display:flex;align-items:center;gap:.9rem;padding-bottom:1rem;"
    "margin-bottom:1.4rem;border-bottom:1px solid #d5dbe3}.masthead .mark{display:flex}"
    ".masthead p{margin:0}.masthead .team{font-size:1.05rem;font-weight:650}"
    ".masthead .event{font-size:.78rem;color:#5c6470}</style>"
)

WIDGET_STYLE = """
.shc-btn { font: 12px/1 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  cursor: pointer; border: 1px solid transparent; border-radius: 999px; background: none;
  color: inherit; padding: 3px 7px; margin-left: .5em; opacity: .3; vertical-align: middle;
  text-transform: none; letter-spacing: 0; white-space: nowrap; }
.shc-btn:hover, .shc-btn:focus-visible { opacity: 1;
  border-color: color-mix(in srgb, currentColor 35%, transparent); }
.shc-btn.shc-has { opacity: 1; background: #fde68a; color: #422006; font-weight: 600; }
.shc-btn.shc-done { opacity: .75; background: #d1fae5; color: #064e3b; }
.shc-row { text-align: right; margin: 0 0 -.3rem; }
.shc-flash { outline: 3px solid #f59e0b; outline-offset: 4px; border-radius: 4px; }
.shc-fab { position: fixed; right: 14px; bottom: 14px; z-index: 9998; opacity: 1; margin: 0;
  padding: 9px 13px; font-size: 13px; background: Canvas; color: CanvasText;
  border: 1px solid color-mix(in srgb, CanvasText 25%, transparent);
  box-shadow: 0 2px 10px rgba(0,0,0,.18); }
.shc-panel { position: fixed; top: 0; right: 0; bottom: 0; z-index: 9999; display: none;
  width: min(27rem, 100vw); overflow-y: auto; padding: 14px 16px 24px; box-sizing: border-box;
  background: Canvas; color: CanvasText; text-align: left;
  font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  border-left: 1px solid color-mix(in srgb, CanvasText 20%, transparent);
  box-shadow: -6px 0 24px rgba(0,0,0,.16); }
.shc-panel.shc-open { display: block; }
.shc-panel * { box-sizing: border-box; }
.shc-head { display: flex; gap: 8px; align-items: flex-start; justify-content: space-between;
  margin-bottom: 10px; }
.shc-title { font-weight: 650; overflow-wrap: anywhere; }
.shc-close { font-size: 20px; line-height: 1; border: 0; background: none; color: inherit;
  cursor: pointer; padding: 2px 6px; }
.shc-thread { border: 1px solid color-mix(in srgb, CanvasText 16%, transparent);
  border-radius: 8px; padding: 9px 11px; margin: 0 0 10px; }
.shc-thread.shc-resolved { opacity: .62; }
.shc-where { font-size: 12px; opacity: .7; margin-bottom: 4px; overflow-wrap: anywhere; }
.shc-comment { margin: 0 0 8px; }
.shc-comment.shc-reply { margin-left: 14px; padding-left: 9px;
  border-left: 2px solid color-mix(in srgb, CanvasText 18%, transparent); }
.shc-meta { font-size: 12px; opacity: .75; }
.shc-kind { display: inline-block; padding: 0 6px; border-radius: 999px; font-size: 11px;
  background: color-mix(in srgb, CanvasText 10%, transparent); margin-right: 4px; }
.shc-text { white-space: pre-wrap; overflow-wrap: anywhere; }
.shc-actions button, .shc-form button { font: inherit; font-size: 12px; cursor: pointer;
  border-radius: 6px; padding: 4px 9px; background: none; color: inherit; margin-right: 6px;
  border: 1px solid color-mix(in srgb, CanvasText 25%, transparent); }
.shc-form { margin-top: 14px; padding-top: 12px;
  border-top: 1px solid color-mix(in srgb, CanvasText 16%, transparent); }
.shc-form input, .shc-form select, .shc-form textarea { font: inherit; width: 100%;
  margin: 0 0 8px; padding: 6px 8px; border-radius: 6px; background: Canvas; color: CanvasText;
  border: 1px solid color-mix(in srgb, CanvasText 25%, transparent); }
.shc-form textarea { min-height: 6.5em; resize: vertical; }
.shc-form .shc-send { background: CanvasText; color: Canvas; font-size: 13px; padding: 7px 14px; }
.shc-note { font-size: 12px; opacity: .75; margin: 0 0 8px; }
.shc-error { color: #b91c1c; font-size: 12px; min-height: 1em; }
.shc-pinning, .shc-pinning * { cursor: crosshair !important; }
@media (hover: none) { .shc-pinning, .shc-pinning * { cursor: pointer !important; } }
.shc-pinning .shc-panel, .shc-pinning .shc-panel * { cursor: auto !important; }
.shc-pinning .shc-btn, .shc-pinning .shc-pin { cursor: pointer !important; }
.shc-pintoggle { bottom: 58px; }
.shc-pintoggle.shc-on { background: #2563eb; color: #fff; border-color: transparent; }
.shc-pin-layer { position: absolute; left: 0; top: 0; width: 0; height: 0; z-index: 9990; }
.shc-pin { position: absolute; width: 26px; height: 26px; margin: -13px 0 0 -13px; padding: 0;
  border-radius: 50%; border: 2px solid #fff; background: #f59e0b; color: #1c1917;
  font: 700 12px/22px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  text-align: center; cursor: pointer; box-shadow: 0 1px 6px rgba(0,0,0,.4); }
.shc-pin.shc-pin-done { background: #10b981; opacity: .8; }
.shc-pin.shc-pin-stale { border: 2px dashed #1c1917; filter: grayscale(.55); }
.shc-pin.shc-pin-draft { background: #2563eb; color: #fff; }
.shc-pin.shc-pin-flash { outline: 4px solid #f59e0b; outline-offset: 3px; }
.shc-edit { font: inherit; font-size: 11px; cursor: pointer; border: 0; background: none;
  color: inherit; opacity: .45; padding: 0 4px; margin-left: 4px; text-decoration: underline; }
.shc-edit.shc-own { opacity: .85; }
.shc-edit:hover, .shc-edit:focus-visible { opacity: 1; }
.shc-editing > .shc-text, .shc-editing > .text { display: none; }
.shc-editor { margin: 4px 0 8px; }
.shc-editor select, .shc-editor textarea { font: inherit; width: 100%; margin: 0 0 6px;
  padding: 6px 8px; border-radius: 6px; background: Canvas; color: CanvasText;
  box-sizing: border-box; border: 1px solid color-mix(in srgb, CanvasText 25%, transparent); }
.shc-editor textarea { min-height: 6em; resize: vertical; }
.shc-editor button { font: inherit; font-size: 12px; cursor: pointer; border-radius: 6px;
  padding: 4px 10px; margin-right: 6px; background: none; color: inherit;
  border: 1px solid color-mix(in srgb, CanvasText 25%, transparent); }
.shc-editor .shc-save { background: CanvasText; color: Canvas; }
.shc-history { font-size: 12px; opacity: .8; margin: 2px 0 6px; }
.shc-history summary { cursor: pointer; }
.shn-root { font: 15px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  text-align: left; }
.shn-root * { box-sizing: border-box; }
.shn-burger { position: fixed; top: 10px; left: 10px; z-index: 9997; width: 40px; height: 40px;
  margin: 0; padding: 0; display: flex; align-items: center; justify-content: center;
  cursor: pointer; border-radius: 10px; background: Canvas; color: CanvasText;
  border: 1px solid color-mix(in srgb, CanvasText 25%, transparent);
  box-shadow: 0 2px 10px rgba(0,0,0,.18); }
.shn-backdrop { position: fixed; top: 0; right: 0; bottom: 0; left: 0; z-index: 10000;
  background: rgba(0,0,0,.42); opacity: 0; visibility: hidden;
  transition: opacity .2s ease, visibility 0s linear .2s; }
.shn-drawer { position: fixed; top: 0; left: 0; bottom: 0; z-index: 10001; margin: 0;
  width: min(19rem, 86vw); overflow-y: auto; padding: 12px 12px 24px; display: block;
  background: Canvas; color: CanvasText; box-shadow: 6px 0 24px rgba(0,0,0,.2);
  transform: translateX(-100%); visibility: hidden;
  transition: transform .2s ease, visibility 0s linear .2s; }
.shn-open .shn-backdrop { opacity: 1; visibility: visible; transition: opacity .2s ease; }
.shn-open .shn-drawer { transform: none; visibility: visible; transition: transform .2s ease; }
.shn-head { display: flex; align-items: center; justify-content: space-between;
  font-weight: 650; padding: 0 4px 8px 10px; }
.shn-close { font-size: 22px; line-height: 1; border: 0; background: none; color: inherit;
  cursor: pointer; padding: 6px 10px; border-radius: 8px; }
.shn-group { margin: 14px 0 2px; padding: 0 10px; font-size: 11px; font-weight: 620;
  text-transform: uppercase; letter-spacing: .07em; opacity: .6; }
.shn-drawer a { display: block; padding: 9px 10px; border-radius: 8px; color: inherit;
  text-decoration: none; overflow-wrap: anywhere; }
.shn-drawer a:hover, .shn-drawer a:focus-visible, .shn-close:hover {
  background: color-mix(in srgb, CanvasText 9%, transparent); }
.shn-drawer a[aria-current] { font-weight: 650;
  background: color-mix(in srgb, CanvasText 13%, transparent); }
.shc-pinning .shn-root, .shc-pinning .shn-root * { cursor: pointer !important; }
@media (prefers-reduced-motion: reduce) {
  .shn-backdrop, .shn-drawer, .shn-open .shn-backdrop, .shn-open .shn-drawer {
    transition: none; } }
@media print { .shc-btn, .shc-panel, .shc-row, .shc-pin-layer, .shn-root {
  display: none !important; } }
"""

WIDGET_SCRIPT = r"""
(function () {
  'use strict';
  var cfg = window.SHARE_PAGE || {};
  var NAME_KEY = 'share.name';
  var threads = [];
  var anchors = {};
  var view = { element: null, replyTo: null, threadId: null, draft: null };
  var panel, list, form, titleBox, replyNote, errorBox, fab;
  var keyByNode = new Map();
  var pinNodes = {};
  var pinMode = false;
  var pinLayer, pinToggle, flashId = null, repaintQueued = false;

  function make(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }
  function norm(text) { return (text || '').replace(/\s+/g, ' ').trim().slice(0, 120); }
  function ownText(node) {
    var copy = node.cloneNode(true);
    copy.querySelectorAll('.shc-btn').forEach(function (b) { b.remove(); });
    return norm(copy.textContent);
  }
  function headingBefore(node) {
    var last = null;
    document.querySelectorAll('h1,h2,h3,h4').forEach(function (h) {
      if (h.compareDocumentPosition(node) & Node.DOCUMENT_POSITION_FOLLOWING) last = h;
    });
    return last ? ownText(last) : '';
  }
  function keyOf(node) {
    if (node.dataset.ckey) return node.dataset.ckey;
    var tag = node.tagName.toLowerCase();
    if (/^h[1-4]$/.test(tag)) return 'h:' + ownText(node);
    if (tag === 'img') {
      var src = node.getAttribute('src') || '';
      if (src && src.indexOf('data:') !== 0) return 'img:' + src.split(/[?#]/)[0].split('/').pop();
      return 'img:' + norm(node.getAttribute('alt'));
    }
    var caption = node.querySelector('caption');
    return 'table:' + (caption ? norm(caption.textContent) : headingBefore(node));
  }
  function labelOf(key) {
    return key === 'page' ? 'Сторінка загалом' : key.replace(/^[a-z]+:/, '');
  }

  function place(node, button) {
    var tag = node.tagName.toLowerCase();
    if (tag === 'img') { node.insertAdjacentElement('afterend', button); return; }
    if (tag === 'table') {
      var row = make('div', 'shc-row');
      row.appendChild(button);
      node.insertAdjacentElement('beforebegin', row);
      return;
    }
    (node.querySelector('[data-cslot]') || node).appendChild(button);
  }
  function addAnchors() {
    var seen = {};
    document.querySelectorAll('[data-ckey],h1,h2,h3,h4,img,table').forEach(function (node) {
      if (node.closest('.shc-panel,[data-nocomment]')) return;
      var key = keyOf(node);
      if (!key || /:$/.test(key)) return;
      seen[key] = (seen[key] || 0) + 1;
      if (seen[key] > 1) key += ' #' + seen[key];
      keyByNode.set(node, key);
      // a data-noanchor element gets no button of its own, but pins can still attach to it
      if (node.hasAttribute('data-noanchor')) {
        anchors[key] = { node: node, button: null };
        return;
      }
      var button = make('button', 'shc-btn');
      button.type = 'button';
      button.title = 'Коментувати';
      button.addEventListener('click', function (event) {
        event.preventDefault();
        event.stopPropagation();
        openPanel(key);
      });
      place(node, button);
      anchors[key] = { node: node, button: button };
    });
  }

  function isOpen(thread) { return thread.status === 'open'; }
  function paintButtons() {
    Object.keys(anchors).forEach(function (key) {
      var own = threads.filter(function (t) { return t.element === key; });
      var open = own.filter(isOpen).length;
      var button = anchors[key].button;
      if (!button) return;
      button.textContent = own.length ? '💬 ' + (open || '✓') : '💬';
      button.classList.toggle('shc-has', open > 0);
      button.classList.toggle('shc-done', own.length > 0 && open === 0);
    });
    if (fab) fab.textContent = '💬 Коментарі сторінки (' + threads.filter(isOpen).length + ')';
  }

  function api(method, url, body) {
    var options = { method: method, credentials: 'same-origin', headers: {} };
    if (body) {
      options.headers['Content-Type'] = 'application/json';
      options.body = JSON.stringify(body);
    }
    return fetch(url, options).then(function (response) {
      if (response.status === 401) {
        location.href = '/login?next=' + encodeURIComponent(location.pathname + location.search);
        throw new Error('Потрібен вхід');
      }
      return response.json().then(function (data) {
        if (!response.ok) throw new Error(data.error || 'Помилка сервера');
        return data;
      });
    });
  }
  function reload() {
    return api('GET', '/api/comments?page=' + encodeURIComponent(cfg.page)).then(function (data) {
      threads = data.threads || [];
      paintButtons();
      renderPins();
      if (panel && panel.classList.contains('shc-open')) renderThreads();
    });
  }
  function author() {
    var name = (form.elements.author.value || '').trim();
    try { localStorage.setItem(NAME_KEY, name); } catch (error) { /* private mode */ }
    return name;
  }

  // ---- editing: a new "edit" event; the earlier text stays in the comment's history
  function storedName() {
    if (form) return (form.elements.author.value || '').trim();
    try { return localStorage.getItem(NAME_KEY) || ''; } catch (error) { return ''; }
  }
  function kindSelect(current) {
    var select = make('select');
    Object.keys(cfg.kinds || {}).forEach(function (value) {
      var option = make('option', '', cfg.kinds[value]);
      option.value = value;
      select.appendChild(option);
    });
    select.value = current;
    return select;
  }
  function openEditor(comment, host, done) {
    if (host.querySelector('.shc-editor')) return;
    var box = make('div', 'shc-editor');
    var kind = kindSelect(comment.kind);
    var text = make('textarea');
    text.value = comment.text;
    if (cfg.maxText) text.maxLength = cfg.maxText;
    var save = make('button', 'shc-save', 'Зберегти');
    var cancel = make('button', '', 'Скасувати');
    var problem = make('div', 'shc-error');
    save.type = cancel.type = 'button';
    function close() { box.remove(); host.classList.remove('shc-editing'); }
    function send() {
      var body = { text: text.value, kind: kind.value, author: storedName() };
      api('POST', '/api/comments/' + encodeURIComponent(comment.id) + '/edit', body)
        .then(function () { close(); done(); }, function (error) {
          problem.textContent = error.message || String(error);
        });
    }
    save.addEventListener('click', send);
    cancel.addEventListener('click', close);
    box.addEventListener('keydown', function (event) {
      if (event.key === 'Escape') { event.stopPropagation(); close(); }
      if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
        event.preventDefault();
        send();
      }
    });
    [kind, text, save, cancel, problem].forEach(function (n) { box.appendChild(n); });
    host.classList.add('shc-editing');
    host.appendChild(box);
    text.focus();
  }
  function editControl(comment, host, done) {
    // no accounts here: a name match only decides how prominent the action is, not who may edit
    var own = !!storedName() && storedName() === comment.author;
    var button = make('button', 'shc-edit' + (own ? ' shc-own' : ''), own ? 'редагувати' : '⋯');
    button.type = 'button';
    button.title = own ? 'Редагувати свій коментар' : 'Редагувати коментар іншого автора';
    button.addEventListener('click', function () {
      var ask = 'Автор цього коментаря — ' + comment.author + '. Редагувати його? ' +
        'Зміну буде підписано вашим ім’ям, а попередній текст лишиться в історії.';
      if (!own && !window.confirm(ask)) return;
      openEditor(comment, host, done);
    });
    return button;
  }
  function editedNote(comment) {
    if (!comment.edited_at) return '';
    var by = comment.edited_by !== comment.author ? ' (' + comment.edited_by + ')' : '';
    return ' · змінено ' + comment.edited_at.slice(0, 16).replace('T', ' ') + by;
  }
  function historyNode(comment) {
    var box = make('details', 'shc-history');
    box.appendChild(make('summary', '', 'історія змін'));
    comment.history.forEach(function (version) {
      var label = (cfg.kinds || {})[version.kind] || version.kind;
      var when = (version.at || '').slice(0, 16).replace('T', ' ');
      box.appendChild(make('div', 'shc-meta', when + ' · ' + version.by + ' · ' + label));
      box.appendChild(make('div', 'shc-text', version.text));
    });
    return box;
  }
  function wireEditButtons() {
    document.querySelectorAll('[data-comment-id]').forEach(function (host) {
      var slot = host.querySelector('[data-edit-slot]') || host;
      slot.appendChild(editControl({
        id: host.dataset.commentId,
        kind: host.dataset.commentKind,
        author: host.dataset.commentAuthor,
        text: host.querySelector('.text').textContent
      }, host, function () { location.reload(); }));
    });
  }
  function commentNode(comment, isReply) {
    var box = make('div', 'shc-comment' + (isReply ? ' shc-reply' : ''));
    var meta = make('div', 'shc-meta');
    meta.appendChild(make('span', 'shc-kind', (cfg.kinds || {})[comment.kind] || comment.kind));
    var when = (comment.at || '').slice(0, 16).replace('T', ' ');
    meta.appendChild(make('span', '', comment.author + ' · ' + when + editedNote(comment)));
    meta.appendChild(editControl(comment, box, reload));
    box.appendChild(meta);
    box.appendChild(make('div', 'shc-text', comment.text));
    if (comment.history && comment.history.length) box.appendChild(historyNode(comment));
    return box;
  }
  function threadNode(thread) {
    var box = make('div', 'shc-thread' + (isOpen(thread) ? '' : ' shc-resolved'));
    var where = whereText(thread);
    if (where) box.appendChild(make('div', 'shc-where', where));
    box.appendChild(commentNode(thread, false));
    (thread.replies || []).forEach(function (reply) { box.appendChild(commentNode(reply, true)); });
    var actions = make('div', 'shc-actions');
    var reply = make('button', '', 'Відповісти');
    reply.type = 'button';
    reply.addEventListener('click', function () { setReply(thread); });
    var toggle = make('button', '', isOpen(thread) ? 'Позначити вирішеним' : 'Відкрити знову');
    toggle.type = 'button';
    toggle.addEventListener('click', function () {
      var action = isOpen(thread) ? 'resolve' : 'reopen';
      api('POST', '/api/comments/' + encodeURIComponent(thread.id) + '/status',
        { action: action, author: author() }).then(reload, showError);
    });
    actions.appendChild(reply);
    actions.appendChild(toggle);
    if (thread.pin && pinNodes[thread.id]) {
      var showPin = make('button', '', 'Показати мітку');
      showPin.type = 'button';
      showPin.addEventListener('click', function () { focusThread(thread.id); });
      actions.appendChild(showPin);
    } else if (!view.element && anchors[thread.element]) {
      var show = make('button', '', 'Показати елемент');
      show.type = 'button';
      show.addEventListener('click', function () { focusElement(thread.element); });
      actions.appendChild(show);
    }
    box.appendChild(actions);
    return box;
  }
  function whereText(thread) {
    var text = '';
    if (!view.element) {
      text = labelOf(thread.element);
      if (thread.element !== 'page' && !anchors[thread.element]) {
        text += ' — елемента немає на цій версії сторінки';
      }
    }
    if (!thread.pin) return text;
    text = '📍 Мітка №' + pinNumber(thread.id) + (text ? ' · ' + text : '');
    if (thread.pin.row) text += ' · рядок «' + thread.pin.row + '»';
    if (!pinRect(thread)) text += ' — місця мітки немає на цій версії сторінки';
    if (isStale(thread)) text += ' — поставлено на попередній версії';
    return text;
  }
  function shownThreads() {
    if (view.draft) return [];
    return threads.filter(function (t) {
      if (view.threadId) return t.id === view.threadId;
      return !view.element || t.element === view.element;
    });
  }
  function renderThreads() {
    if (view.draft) titleBox.textContent = 'Нова мітка · ' + labelOf(view.draft.element);
    else if (view.threadId) titleBox.textContent = 'Мітка №' + pinNumber(view.threadId);
    else titleBox.textContent = view.element ? labelOf(view.element) : 'Усі коментарі сторінки';
    var shown = shownThreads();
    var empty = view.draft ? 'Напишіть коментар до позначеного місця.' : 'Тут ще немає коментарів.';
    list.textContent = '';
    if (!shown.length) list.appendChild(make('p', 'shc-note', empty));
    shown.forEach(function (thread) { list.appendChild(threadNode(thread)); });
  }
  function setReply(thread) {
    view.replyTo = thread ? thread.id : null;
    replyNote.textContent = thread
      ? 'Відповідь на коментар: ' + thread.author + ' (натисніть, щоб скасувати)'
      : (view.draft ? 'Коментар буде прив’язано до мітки.'
        : (view.element ? '' : 'Новий коментар стосуватиметься сторінки загалом.'));
    form.elements.kind.value = thread ? 'answer' : 'question';
    if (thread) form.elements.text.focus();
  }
  function showError(error) { errorBox.textContent = error.message || String(error); }

  function submit(event) {
    event.preventDefault();
    errorBox.textContent = '';
    var body = {
      page: cfg.page,
      element: view.element || 'page',
      author: author(),
      kind: form.elements.kind.value,
      text: form.elements.text.value,
      parent: view.replyTo
    };
    if (view.draft) {
      body.element = view.draft.element;
      body.pin = view.draft.pin;
      body.parent = null;
    } else if (view.replyTo) {
      var parent = threads.filter(function (t) { return t.id === view.replyTo; })[0];
      if (parent) body.element = parent.element;
    }
    api('POST', '/api/comments', body).then(function (data) {
      var next = view.draft && data.comment ? data.comment.id : view.threadId;
      form.elements.text.value = '';
      view.draft = null;
      setReply(null);
      return reload().then(function () { if (next) openThread(next); });
    }).catch(showError);
  }

  function field(tag, name, placeholder, limit) {
    var node = make(tag);
    node.name = name;
    if (placeholder) node.placeholder = placeholder;
    if (limit) node.maxLength = limit;
    return node;
  }
  function buildForm() {
    form = make('form', 'shc-form');
    replyNote = make('div', 'shc-note');
    replyNote.addEventListener('click', function () { setReply(null); });
    var name = field('input', 'author', 'Ваше ім’я', cfg.maxAuthor);
    try { name.value = localStorage.getItem(NAME_KEY) || ''; } catch (error) { /* private mode */ }
    var kind = field('select', 'kind');
    Object.keys(cfg.kinds || {}).forEach(function (value) {
      var option = make('option', '', cfg.kinds[value]);
      option.value = value;
      kind.appendChild(option);
    });
    var text = field('textarea', 'text', 'Питання, зауваження, уточнення…', cfg.maxText);
    text.required = true;
    var send = make('button', 'shc-send', 'Надіслати');
    send.type = 'submit';
    errorBox = make('div', 'shc-error');
    [replyNote, name, kind, text, send, errorBox].forEach(function (n) { form.appendChild(n); });
    form.addEventListener('submit', submit);
  }
  function buildPanel() {
    panel = make('aside', 'shc-panel');
    var head = make('div', 'shc-head');
    titleBox = make('div', 'shc-title');
    var close = make('button', 'shc-close', '×');
    close.type = 'button';
    close.title = 'Закрити';
    close.addEventListener('click', function () {
      panel.classList.remove('shc-open');
      view.draft = null;
      renderPins();
    });
    head.appendChild(titleBox);
    head.appendChild(close);
    list = make('div');
    buildForm();
    [head, list, form].forEach(function (n) { panel.appendChild(n); });
    document.body.appendChild(panel);
    fab = make('button', 'shc-btn shc-fab');
    fab.type = 'button';
    fab.addEventListener('click', function () { openPanel(null); });
    document.body.appendChild(fab);
    pinToggle = make('button', 'shc-btn shc-fab shc-pintoggle');
    pinToggle.type = 'button';
    pinToggle.addEventListener('click', function () { setPinMode(!pinMode); });
    document.body.appendChild(pinToggle);
    pinLayer = make('div', 'shc-pin-layer');
    document.body.appendChild(pinLayer);
    setPinMode(false);
  }
  function openPanel(key) {
    view.element = key;
    view.threadId = null;
    view.draft = null;
    renderPins();
    setReply(null);
    errorBox.textContent = '';
    renderThreads();
    panel.classList.add('shc-open');
  }
  function focusElement(key) {
    var anchor = anchors[key];
    if (!anchor) { openPanel(null); return; }
    anchor.node.scrollIntoView({ behavior: 'smooth', block: 'center' });
    anchor.node.classList.add('shc-flash');
    setTimeout(function () { anchor.node.classList.remove('shc-flash'); }, 2500);
    openPanel(key);
  }
  function openThread(id) {
    var thread = threads.filter(function (t) { return t.id === id; })[0];
    if (!thread) { openPanel(null); return; }
    view.element = null;
    view.threadId = id;
    view.draft = null;
    errorBox.textContent = '';
    renderPins();
    renderThreads();
    setReply(thread);
    panel.classList.add('shc-open');
  }
  function openDraft(draft) {
    view.element = null;
    view.threadId = null;
    view.draft = draft;
    errorBox.textContent = '';
    renderPins();
    renderThreads();
    setReply(null);
    panel.classList.add('shc-open');
    form.elements.text.focus();
  }

  // ---- pins: a comment attached to a point of an element, stored as fractions of its box
  function clamp(value) { return Math.min(1, Math.max(0, value)); }
  function pageHeadings() {
    return Array.prototype.filter.call(document.querySelectorAll('h1,h2,h3,h4'), function (h) {
      return !h.closest('.shc-panel');
    });
  }
  function sectionRect(heading) {
    // the block a heading opens: from the heading up to the next heading of the page
    var all = pageHeadings();
    var next = all[all.indexOf(heading) + 1];
    var range = document.createRange();
    range.setStartBefore(heading);
    // the fixed menu sits at the end of the body and would stretch the last section's box
    var tail = document.querySelector('.shn-root') || panel;
    if (next) range.setEndBefore(next); else range.setEndBefore(tail);
    return range.getBoundingClientRect();
  }
  function tableRows(table) {
    var seen = {};
    var rows = [];
    table.querySelectorAll('tr').forEach(function (row) {
      if (row.closest('table') !== table || !row.cells.length) return;
      var key = ownText(row.cells[0]);
      seen[key] = (seen[key] || 0) + 1;
      rows.push({ node: row, key: seen[key] > 1 ? key + ' #' + seen[key] : key });
    });
    return rows;
  }
  function fingerprint(node, key) {
    return node.naturalWidth + 'x' + node.naturalHeight + '|' + key.replace(/^img:/, '');
  }
  function pinRect(thread) {
    var pin = thread.pin;
    if (pin.scope === 'page') return document.body.getBoundingClientRect();
    var anchor = anchors[thread.element];
    if (!anchor) return null;
    if (pin.scope === 'section') return sectionRect(anchor.node);
    if (pin.scope !== 'row') return anchor.node.getBoundingClientRect();
    var row = tableRows(anchor.node).filter(function (r) { return r.key === pin.row; })[0];
    return row ? row.node.getBoundingClientRect() : null;
  }
  function isStale(thread) {
    var anchor = anchors[thread.element];
    if (!thread.pin || !anchor || anchor.node.tagName !== 'IMG') return false;
    if (thread.run && cfg.run && thread.run !== cfg.run) return true;
    var node = anchor.node;
    if (!thread.pin.fingerprint || !node.complete || !node.naturalWidth) return false;
    return thread.pin.fingerprint !== fingerprint(node, thread.element);
  }
  function pinThreads() { return threads.filter(function (t) { return !!t.pin; }); }
  function pinNumber(id) {
    return pinThreads().map(function (t) { return t.id; }).indexOf(id) + 1;
  }
  function pinNode(cls, text, rect, pin, origin) {
    var node = make('button', 'shc-pin' + cls, text);
    node.type = 'button';
    node.style.left = (rect.left - origin.left + pin.x * rect.width) + 'px';
    node.style.top = (rect.top - origin.top + pin.y * rect.height) + 'px';
    pinLayer.appendChild(node);
    return node;
  }
  function renderPins() {
    if (!pinLayer) return;
    pinLayer.textContent = '';
    pinNodes = {};
    var origin = pinLayer.getBoundingClientRect();
    pinThreads().forEach(function (thread, index) {
      var rect = pinRect(thread);
      // a missing element has no box; a hidden one (closed <details>) has an empty box
      if (!rect || (!rect.width && !rect.height)) return;
      var stale = isStale(thread);
      var cls = (isOpen(thread) ? '' : ' shc-pin-done') + (stale ? ' shc-pin-stale' : '') +
        (thread.id === flashId ? ' shc-pin-flash' : '');
      var node = pinNode(cls, String(index + 1), rect, thread.pin, origin);
      node.title = thread.author + ': ' + thread.text.slice(0, 80) +
        (stale ? ' (поставлено на попередній версії)' : '');
      node.addEventListener('click', function (event) {
        event.stopPropagation();
        openThread(thread.id);
      });
      pinNodes[thread.id] = node;
    });
    if (view.draft) pinNode(' shc-pin-draft', '+', view.draft.rect(), view.draft.pin, origin);
  }
  function queueRepaint() {
    if (repaintQueued) return;
    repaintQueued = true;
    requestAnimationFrame(function () { repaintQueued = false; renderPins(); });
  }
  function draftAt(element, scope, boxOf, x, y, extra) {
    var rect = boxOf();
    var pin = { scope: scope, x: clamp((x - rect.left) / (rect.width || 1)),
      y: clamp((y - rect.top) / (rect.height || 1)) };
    Object.keys(extra || {}).forEach(function (name) { pin[name] = extra[name]; });
    return { element: element, pin: pin, rect: boxOf };
  }
  function rowDraft(table, key, row, target, x, y) {
    var found = tableRows(table).filter(function (r) { return r.node === row; })[0];
    if (!found) return null;
    var cell = target.closest('td,th');
    var extra = { row: found.key };
    if (cell && cell.parentElement === row) extra.col = cell.cellIndex;
    return draftAt(key, 'row', function () { return row.getBoundingClientRect(); }, x, y, extra);
  }
  function resolveClick(target, x, y) {
    var row = null;
    for (var node = target; node && node !== document.body; node = node.parentElement) {
      if (node.tagName === 'TR' && !row) row = node;
      var key = keyByNode.get(node);
      if (!key) continue;
      if (node.tagName === 'TABLE' && row) {
        var draft = rowDraft(node, key, row, target, x, y);
        if (draft) return draft;
      }
      var extra = node.tagName === 'IMG' ? { fingerprint: fingerprint(node, key) } : {};
      var hit = node;
      var box = function () { return hit.getBoundingClientRect(); };
      return draftAt(key, 'element', box, x, y, extra);
    }
    // plain text between elements: attach to the section of the nearest heading above the click
    var heading = null;
    pageHeadings().forEach(function (h) {
      if (keyByNode.has(h) && h.getBoundingClientRect().top <= y) heading = h;
    });
    if (heading && sectionRect(heading).height) {
      var section = function () { return sectionRect(heading); };
      return draftAt(keyByNode.get(heading), 'section', section, x, y);
    }
    var whole = function () { return document.body.getBoundingClientRect(); };
    return draftAt('page', 'page', whole, x, y);
  }
  function setPinMode(on) {
    pinMode = on;
    document.documentElement.classList.toggle('shc-pinning', on);
    pinToggle.textContent = on ? '✕ Скасувати мітку' : '📍 Поставити мітку';
    pinToggle.title = 'Натисніть на будь-яке місце сторінки, щоб залишити там коментар';
    pinToggle.classList.toggle('shc-on', on);
    pinToggle.setAttribute('aria-pressed', String(on));
  }
  function onPinClick(event) {
    if (!pinMode) return;
    if (event.target.closest('.shc-panel,.shc-btn,.shc-pin,[data-nocomment]')) return;
    event.preventDefault();
    event.stopPropagation();
    var draft = resolveClick(event.target, event.clientX, event.clientY);
    setPinMode(false);
    openDraft(draft);
  }
  function wirePins() {
    document.addEventListener('click', onPinClick, true);
    document.addEventListener('keydown', function (event) {
      if (event.key !== 'Escape' || (!pinMode && !view.draft)) return;
      setPinMode(false);
      view.draft = null;
      renderPins();
      if (panel.classList.contains('shc-open')) renderThreads();
    });
    window.addEventListener('resize', queueRepaint);
    window.addEventListener('load', queueRepaint);
    // capture: "load" of images, "toggle" of <details> and scrolling of inner boxes do not bubble
    document.addEventListener('load', queueRepaint, true);
    document.addEventListener('toggle', queueRepaint, true);
    document.addEventListener('scroll', function (event) {
      if (event.target !== document) queueRepaint();
    }, { capture: true, passive: true });
    if (window.ResizeObserver) new ResizeObserver(queueRepaint).observe(document.body);
  }
  function focusThread(id) {
    var thread = threads.filter(function (t) { return t.id === id; })[0];
    if (!thread) { openPanel(null); return; }
    var anchor = anchors[thread.element];
    var folded = anchor && anchor.node.closest('details');
    if (folded) folded.open = true;
    flashId = id;
    setTimeout(function () { flashId = null; renderPins(); }, 3000);
    openThread(id);
    var target = pinNodes[id] || (anchor && anchor.node);
    if (target) target.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }
  function followHash() {
    var byId = /^#c-([0-9a-f]+)$/.exec(location.hash);
    if (byId) { focusThread(byId[1]); return; }
    var match = /^#c=(.*)$/.exec(location.hash);
    if (match) focusElement(decodeURIComponent(match[1]));
  }
  function wireStatusButtons() {
    document.querySelectorAll('[data-status-id]').forEach(function (button) {
      button.addEventListener('click', function () {
        var name = '';
        try { name = localStorage.getItem(NAME_KEY) || ''; } catch (error) { /* private mode */ }
        api('POST', '/api/comments/' + encodeURIComponent(button.dataset.statusId) + '/status',
          { action: button.dataset.statusAction, author: name })
          .then(function () { location.reload(); }, function (error) { alert(error.message); });
      });
    });
  }
  function taskPost(id, action, body) {
    try { body.author = localStorage.getItem(NAME_KEY) || ''; } catch (error) { body.author = ''; }
    api('POST', '/api/tasks/' + encodeURIComponent(id) + '/' + action, body)
      .then(function () { location.reload(); }, function (error) { alert(error.message); });
  }
  function wireTasks() {
    var OPEN_KEY = 'share.openTasks';
    var open = [];
    try {
      open = JSON.parse(sessionStorage.getItem(OPEN_KEY) || '[]');
    } catch (error) { open = []; }
    document.querySelectorAll('[data-task-card]').forEach(function (card) {
      // why: a status change reloads the page; the cards a person opened should stay open
      if (open.indexOf(card.dataset.taskCard) >= 0) card.open = true;
      card.addEventListener('toggle', function () {
        var ids = [];
        document.querySelectorAll('[data-task-card]').forEach(function (other) {
          if (other.open) ids.push(other.dataset.taskCard);
        });
        try { sessionStorage.setItem(OPEN_KEY, JSON.stringify(ids)); } catch (error) { /* ok */ }
      });
    });
    document.querySelectorAll('[data-task-status]').forEach(function (button) {
      button.addEventListener('click', function () {
        var body = { status: button.dataset.taskStatus };
        var field = document.querySelector('[data-task-result="' + button.dataset.taskId + '"]');
        var written = field ? field.value.trim() : '';
        if (written) {
          body.note = written;
        } else if (body.status === 'done') {
          // why: a closed task with no trace of its answer leaves the team guessing what came out
          var note = prompt('Що вийшло? Напишіть результат або де його знайти. '
            + 'Можна лишити порожнім.', '');
          if (note === null) return;
          body.note = note;
        }
        taskPost(button.dataset.taskId, 'status', body);
      });
    });
    document.querySelectorAll('[data-task-result-save]').forEach(function (button) {
      button.addEventListener('click', function () {
        var id = button.dataset.taskResultSave;
        var field = document.querySelector('[data-task-result="' + id + '"]');
        var text = field ? field.value.trim() : '';
        if (!text) { alert('Напишіть результат перед збереженням.'); return; }
        // why: the result rides on a status event, so saving repeats the current status
        taskPost(id, 'status', { status: button.dataset.taskCurrent, note: text });
      });
    });
    document.querySelectorAll('[data-task-step]').forEach(function (box) {
      box.addEventListener('change', function () {
        var step = parseInt(box.dataset.taskStep, 10);
        taskPost(box.dataset.taskId, 'step', { step: step, checked: box.checked });
      });
    });
  }
  // The header is generated for offline reports too, so the link home is added here,
  // where a dashboard is known to exist.
  function linkMasthead() {
    var head = document.querySelector('.masthead');
    if (!head || head.closest('a')) return;
    var link = document.createElement('a');
    link.href = '/';
    link.title = 'На головну';
    link.style.cssText = 'display:block;color:inherit;text-decoration:none';
    head.parentNode.insertBefore(link, head);
    link.appendChild(head);
  }
  // ---- navigation drawer: the server renders the links, the script only opens and closes it
  function clearOfBurger(burger) {
    // why: pages differ in width and top spacing; content moves down only where the button
    // would otherwise sit on it
    var body = document.body;
    body.style.paddingTop = '';
    var style = getComputedStyle(body);
    var box = body.getBoundingClientRect();
    var button = burger.getBoundingClientRect();
    var gap = button.top;
    if (box.left + parseFloat(style.paddingLeft) >= button.right + gap) return;
    var top = box.top + window.scrollY + parseFloat(style.paddingTop);
    var missing = button.bottom + gap - top;
    if (missing > 0) body.style.paddingTop = (parseFloat(style.paddingTop) + missing) + 'px';
  }
  function wireDrawer() {
    var root = document.querySelector('.shn-root');
    if (!root) return;
    var burger = root.querySelector('.shn-burger');
    var drawer = root.querySelector('.shn-drawer');
    function isShown() { return root.classList.contains('shn-open'); }
    function setShown(on) {
      root.classList.toggle('shn-open', on);
      burger.setAttribute('aria-expanded', String(on));
      (on ? drawer.querySelector('a[aria-current]') || drawer.querySelector('a') : burger).focus();
    }
    function hide() { if (isShown()) setShown(false); }
    burger.addEventListener('click', function () { setShown(!isShown()); });
    root.querySelector('.shn-backdrop').addEventListener('click', hide);
    root.querySelector('.shn-close').addEventListener('click', hide);
    drawer.addEventListener('click', function (event) { if (event.target.closest('a')) hide(); });
    document.addEventListener('keydown', function (event) { if (event.key === 'Escape') hide(); });
    clearOfBurger(burger);
    window.addEventListener('resize', function () { clearOfBurger(burger); });
  }
  function start() {
    wireDrawer();
    linkMasthead();
    wireStatusButtons();
    wireEditButtons();
    wireTasks();
    if (!cfg.page || cfg.anchors === false) return;
    addAnchors();
    buildPanel();
    wirePins();
    paintButtons();
    window.addEventListener('hashchange', followHash);
    reload().then(followHash).catch(function () { /* readable without comments */ });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
  else start();
})();
"""


def _script_json(value: Any) -> str:
    """JSON that is safe inside a ``<script>`` element."""
    return json.dumps(value, ensure_ascii=False).replace("<", "\\u003c").replace("&", "\\u0026")


def widget_markup(
    page: str,
    run: str | None = None,
    anchors: bool = True,
    open_comments: int | None = None,
) -> str:
    """The style, the navigation drawer and the script elements for one page.

    Args:
        page: stable key the page's comments are stored under.
        run: the run this page shows, when it is a run page.
        anchors: False to skip comment buttons and keep only the status toggles.
        open_comments: number shown next to the drawer's comments link; None leaves it out.
    """
    settings = {
        "page": page,
        "run": run,
        "anchors": anchors,
        "kinds": KINDS,
        "maxAuthor": MAX_AUTHOR_LENGTH,
        "maxText": MAX_TEXT_LENGTH,
    }
    return (
        f"<style>{WIDGET_STYLE}</style>"
        f"{drawer_markup(page, open_comments)}"
        f"<script>window.SHARE_PAGE = {_script_json(settings)};</script>"
        f"<script>{WIDGET_SCRIPT}</script>"
    )


def _with_masthead(document: str) -> str:
    """Give a page the team header when it has none, so the logo leads home everywhere."""
    if MASTHEAD_MARK in document:
        return document
    body = BODY_START.search(document)
    if body is None:
        return document
    header = f"{MASTHEAD_STYLE}<div data-nocomment>{masthead()}</div>"
    return document[: body.end()] + header + document[body.end() :]


def _with_viewport(document: str) -> str:
    """Give a page a viewport when it declares none.

    Without one a phone lays the page out about 980 px wide and shrinks it, so the
    text and the menu button come out too small to read or tap.
    """
    head = HEAD_START.search(document)
    if head is None or VIEWPORT_MARK.search(document):
        return document
    return document[: head.end()] + VIEWPORT + document[head.end() :]


def inject_widget(
    document: str,
    page: str,
    run: str | None = None,
    anchors: bool = True,
    open_comments: int | None = None,
) -> str:
    """Add the comment widget and the navigation drawer to an HTML document.

    Args:
        document: the page as stored or rendered.
        page: stable key the page's comments are stored under; empty for a page
            that takes no comments and only needs the navigation.
        run: the run this page shows, when it is a run page.
        anchors: False to skip comment buttons and keep only the status toggles.
        open_comments: number shown next to the drawer's comments link; None leaves it out.

    Returns:
        The document with the widget before its last ``</body>``, or appended
        when the document has no body end tag.
    """
    markup = widget_markup(page, run, anchors, open_comments)
    document = _with_viewport(_with_masthead(document))
    position = document.lower().rfind(BODY_END)
    if position < 0:
        return document + markup
    return document[:position] + markup + document[position:]
