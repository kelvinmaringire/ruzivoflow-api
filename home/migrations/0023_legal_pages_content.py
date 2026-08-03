"""Seeds the Privacy Policy and Terms of Service with real, site-specific copy.

The previous values were a short stub whose smart quotes had been corrupted into
mojibake ("we" rendering as a mangled sequence), and they were never reachable by
the SPA anyway. Everything here is plain ASCII punctuation so it survives any
copy/paste or encoding round-trip, and every factual claim is drawn from the
codebase:

  * Google Gemini powers the AI assistant (node_editor/ai_assistant)
  * Paystack is the payment gateway, charging in ZAR (pricing/gateways)
  * Google sign-in via django-allauth, JWT sessions held in localStorage
  * Tawk.to provides the support chat widget (src/App.vue)
  * Profile fields come from accounts.ExtendedUser

Editors own this copy from here on: it is ordinary rich text in the Legal panel
of the home page.
"""

import json
import uuid

from django.db import migrations


LAST_UPDATED = "3 August 2026"

PRIVACY_POLICY = """
<h2>Privacy Policy</h2>
<p><b>Last updated:</b> {updated}</p>

<p>This Privacy Policy explains how Ruzivoflow ("Ruzivoflow", "we", "us" or
"our") collects, uses, shares and protects personal information when you visit
our website, use the Ruzivoflow web application, or use the Ruzivoflow desktop
app for Windows (together, the "Service").</p>

<p>We are based in South Africa and process personal information in line with
the Protection of Personal Information Act 4 of 2013 ("POPIA"). If you are in
the European Economic Area or the United Kingdom, we also aim to meet the
standards of the General Data Protection Regulation ("GDPR").</p>

<h2>1. Information we collect</h2>

<h3>1.1 Information you give us</h3>
<ul>
<li><b>Account details:</b> username, email address, and a password that we
store only as a salted hash. If you sign in with Google, we receive your basic
Google profile and email address instead of a password.</li>
<li><b>Profile details:</b> optional information you choose to add, such as your
name, company name, phone number, physical address, date of birth, gender and a
profile picture.</li>
<li><b>Billing details:</b> your selected plan, billing cycle and payment
history. Card details are entered on the payment provider's own checkout page.
We never see or store your full card number.</li>
<li><b>Support messages:</b> anything you send us by email or through the chat
widget on our site.</li>
</ul>

<h3>1.2 Content you create or upload</h3>
<ul>
<li><b>Workflows:</b> the nodes, connections, settings and Python code that make
up the workflows you build.</li>
<li><b>Files and data:</b> spreadsheets, CSV files, JSON files, images and other
documents you upload so that a workflow can process them, plus the outputs your
workflows produce.</li>
</ul>
<p>We treat your workflows and uploaded files as confidential. We do not sell
them, and we do not use them to train any machine learning model of our own.</p>

<h3>1.3 Information collected automatically</h3>
<ul>
<li><b>Technical data:</b> IP address, browser and device type, operating
system, pages viewed and timestamps, recorded in ordinary server logs.</li>
<li><b>Local storage:</b> after you sign in, your browser or the desktop app
stores a session token so that you stay signed in. Clearing your browser storage
or signing out removes it.</li>
</ul>

<h2>2. How we use your information</h2>
<ul>
<li>To create and administer your account and keep you signed in.</li>
<li>To run the Service: storing your workflows, executing them on our servers,
and returning the results.</li>
<li>To process payments, manage subscriptions and apply plan limits.</li>
<li>To answer support requests and communicate about the Service, including
notices about security, billing or material changes.</li>
<li>To monitor, secure, debug and improve the Service.</li>
<li>To comply with legal obligations and to establish, exercise or defend legal
claims.</li>
</ul>

<h3>Our lawful basis</h3>
<p>We process personal information because it is necessary to perform our
contract with you (providing the Service), because we have a legitimate interest
in operating and securing the Service, because you have consented (for optional
features such as the AI assistant), or because the law requires it.</p>

<h2>3. Artificial intelligence features</h2>
<p>Ruzivoflow includes an optional AI assistant that can plan workflows and
draft Python code. When you use it, the prompt you write and the relevant data
you attach - which may include column names and sample rows from your file - are
sent to <b>Google Gemini</b> so that a response can be generated. That processing
is subject to Google's terms and privacy commitments for its AI services.</p>
<p>If you would prefer that your data is not sent to a third-party model, simply
do not use the AI assistant features. Every other part of Ruzivoflow works
without them.</p>
<p>AI output can be wrong. Review anything the assistant produces before you rely
on it.</p>

<h2>4. Payments</h2>
<p>Paid plans are billed in South African Rand (ZAR) through <b>Paystack</b>, our
payment provider. When you pay, Paystack collects and processes your card or
banking details directly under its own privacy policy. Ruzivoflow receives only
confirmation of the outcome, the amount, the currency and a reference for the
transaction.</p>

<h2>5. Who we share information with</h2>
<p>We do not sell your personal information. We share it only with service
providers who help us run Ruzivoflow, and only as far as they need it:</p>
<ul>
<li><b>Google</b> - sign-in with Google, and the Gemini model behind the AI
assistant.</li>
<li><b>Paystack</b> - payment processing for paid plans.</li>
<li><b>Tawk.to</b> - the live chat widget on our public pages.</li>
<li><b>Hosting and infrastructure providers</b> - the servers, databases and
backups that store your account and your workflows.</li>
</ul>
<p>We may also disclose information where the law requires it, to enforce our
Terms of Service, to protect the rights or safety of our users or the public, or
as part of a merger, acquisition or sale of assets - in which case we will tell
you before your information becomes subject to a different privacy policy.</p>

<h2>6. International transfers</h2>
<p>Some of the providers above process information outside South Africa. Where
that happens, we rely on the recipient being subject to laws or binding
agreements that give your information a level of protection comparable to
POPIA.</p>

<h2>7. How long we keep information</h2>
<ul>
<li><b>Account and profile:</b> for as long as your account is open.</li>
<li><b>Workflows and uploaded files:</b> until you delete them, or until your
account is deleted.</li>
<li><b>Billing records:</b> for as long as tax and company law require, which is
normally five years.</li>
<li><b>Server logs:</b> for a short period for security and troubleshooting.</li>
</ul>
<p>When you delete your account we delete or anonymise your personal information,
except where we must keep it to meet a legal obligation. Copies may persist in
encrypted backups for a limited period before being overwritten.</p>

<h2>8. Security</h2>
<p>We protect the Service with measures including encrypted connections (HTTPS),
hashed passwords, signed session tokens with a limited lifetime, access controls
that keep one account's workflows separate from another's, and regular
updates.</p>
<p>No online service can promise perfect security. Please use a strong, unique
password and tell us immediately if you believe your account has been
compromised.</p>

<h2>9. Your rights</h2>
<p>Subject to the conditions in POPIA (and the GDPR where it applies), you may:</p>
<ul>
<li>ask what personal information we hold about you and request a copy;</li>
<li>ask us to correct or complete information that is inaccurate;</li>
<li>ask us to delete information we no longer have grounds to keep;</li>
<li>object to processing based on our legitimate interests;</li>
<li>ask us to restrict processing while a dispute is resolved;</li>
<li>request your data in a portable format; and</li>
<li>withdraw consent at any time, without affecting processing already carried
out.</li>
</ul>
<p>Most of these you can do yourself from your profile page. For anything else,
contact us using the details below. You also have the right to complain to the
Information Regulator of South Africa
(<a href="https://inforegulator.org.za">inforegulator.org.za</a>).</p>

<h2>10. Cookies and similar technologies</h2>
<p>We keep this simple. We use browser storage to keep you signed in and to
remember interface preferences, and cookies that are strictly necessary for the
site to work. Our support chat provider sets its own cookies when the widget
loads. We do not run advertising trackers.</p>

<h2>11. Children</h2>
<p>Ruzivoflow is not intended for children under 18, and we do not knowingly
collect their personal information. If you believe a child has given us personal
information, contact us and we will delete it.</p>

<h2>12. Changes to this policy</h2>
<p>We may update this policy as the Service develops. We will change the "Last
updated" date above, and for material changes we will give notice in the app or
by email before they take effect.</p>

<h2>13. Contact us</h2>
<p>For any privacy question, or to exercise a right listed above, contact our
Information Officer:</p>
<ul>
<li>Email: <a href="mailto:ruzivoflow@gmail.com">ruzivoflow@gmail.com</a></li>
<li>Phone: <a href="tel:+27658261000">065 826 1000</a></li>
<li>Address: Beach Club, Hermanus, Western Cape, South Africa</li>
</ul>
""".strip().format(updated=LAST_UPDATED)


TERMS_OF_SERVICE = """
<h2>Terms of Service</h2>
<p><b>Last updated:</b> {updated}</p>

<p>These Terms of Service ("Terms") are an agreement between you and Ruzivoflow
("Ruzivoflow", "we", "us" or "our"). They govern your use of the Ruzivoflow
website, web application and Windows desktop app (together, the "Service"). By
creating an account or using the Service, you agree to these Terms. If you do
not agree, please do not use the Service.</p>

<h2>1. Your account</h2>
<ul>
<li>You must be at least 18 years old, or have the consent of a parent or
guardian, to use the Service.</li>
<li>You are responsible for the accuracy of your account details, for keeping
your password secure, and for everything done through your account.</li>
<li>Tell us promptly if you suspect unauthorised use of your account.</li>
<li>If you create an account for an organisation, you confirm you are authorised
to accept these Terms on its behalf.</li>
</ul>

<h2>2. Plans, billing and refunds</h2>
<ul>
<li>Ruzivoflow offers a free plan and paid plans. The features and limits of
each plan are described on our pricing page.</li>
<li>Paid plans are billed in advance in South African Rand (ZAR) through our
payment provider, Paystack, on the monthly or annual cycle you choose.</li>
<li>Prices exclude any taxes that may apply unless we state otherwise.</li>
<li>Your plan stays active until the end of the period you paid for. You may
cancel at any time; cancellation stops future charges and takes effect at the
end of the current period.</li>
<li>Except where the law requires otherwise, payments already made are
non-refundable. If you believe you have been charged in error, contact us and we
will investigate.</li>
<li>We may change our prices. We will give reasonable notice before a change
affects your next renewal.</li>
<li>If a payment fails or is reversed, we may downgrade your account to the free
plan or suspend access until it is resolved.</li>
</ul>

<h2>3. Acceptable use</h2>
<p>You agree not to:</p>
<ul>
<li>break any law, or infringe anyone's intellectual property or privacy
rights;</li>
<li>upload data you do not have the right to use or process;</li>
<li>upload malware, or use the Service to attack, probe or disrupt any system;
</li>
<li>attempt to gain access to another account, or to parts of our
infrastructure you are not authorised to use;</li>
<li>reverse engineer, decompile or copy the Service, except to the extent the
law expressly allows;</li>
<li>resell or redistribute the Service without our written permission;</li>
<li>use automated means to place unreasonable load on the Service, or work
around the limits of your plan;</li>
<li>use the Service to generate or distribute unlawful, harmful, deceptive or
abusive material.</li>
</ul>

<h2>4. Your content</h2>
<p>You keep all rights in the workflows, files, data and code you upload or
create ("Your Content"). We claim no ownership over it.</p>
<p>You grant us a limited, non-exclusive, worldwide licence to host, store,
copy, transmit and process Your Content strictly so that we can operate the
Service for you - for example, running a workflow, storing a file, or creating a
backup. This licence ends when you delete the content or close your account,
apart from copies held briefly in routine backups.</p>
<p>You are responsible for having the right to use Your Content and for keeping
your own copies of anything important.</p>

<h2>5. Our intellectual property</h2>
<p>The Service, including its software, node library, design, documentation and
the Ruzivoflow name and logo, belongs to us and our licensors. These Terms give
you a limited, non-exclusive, non-transferable right to use the Service while
your account is in good standing, and nothing more.</p>

<h2>6. AI features</h2>
<p>The Service includes an optional AI assistant that can suggest workflows and
draft Python code. You should know that:</p>
<ul>
<li>your prompt and the data you attach are sent to a third-party model
provider (Google Gemini) to generate a response;</li>
<li>AI output can be inaccurate, incomplete or unsuitable, and you remain
responsible for reviewing and testing anything it produces before you rely on
it;</li>
<li>we make no promise that generated code or suggestions are correct, safe or
fit for any purpose;</li>
<li>you must not use the AI features to produce unlawful or harmful
material.</li>
</ul>

<h2>7. Desktop app</h2>
<p>We grant you a personal, revocable, non-exclusive licence to install and use
the Ruzivoflow desktop app on devices you control, subject to these Terms. The
desktop app connects to the same account and servers as the web app, and needs
an internet connection to run workflows. We may issue updates, and older
versions may stop working over time.</p>

<h2>8. Third-party services</h2>
<p>The Service works alongside third parties, including Google (sign-in and the
AI model), Paystack (payments) and our support chat provider. Their services are
governed by their own terms and privacy policies. We are not responsible for
third-party services, and if you connect a workflow to an external API you are
responsible for complying with that provider's terms.</p>

<h2>9. Availability and support</h2>
<p>We work to keep the Service available and reliable, but we do not guarantee
uninterrupted access. We may carry out maintenance, and we may add, change or
remove features. If we discontinue a material feature or the Service itself, we
will give you reasonable notice so you can export your work.</p>

<h2>10. Suspension and termination</h2>
<p>You may stop using the Service and delete your account at any time. We may
suspend or terminate your account if you materially breach these Terms, if your
use puts the Service or other users at risk, if payment fails, or if we are
required to do so by law. Where it is reasonable to do so, we will warn you
first and give you a chance to put things right.</p>
<p>After termination we will delete your data as described in our Privacy
Policy. Sections that by their nature should survive - including content
ownership, disclaimers, limitation of liability, indemnity and governing law -
continue to apply.</p>

<h2>11. Disclaimers</h2>
<p>To the maximum extent permitted by law, the Service is provided "as is" and
"as available". We do not warrant that it will be error-free, uninterrupted,
secure, or that results obtained from it will be accurate or reliable.
Ruzivoflow is a tool: decisions you take on the basis of its output remain your
responsibility.</p>

<h2>12. Limitation of liability</h2>
<p>To the maximum extent permitted by law, neither party is liable for indirect,
incidental, special or consequential loss, or for loss of profits, revenue,
goodwill or data, arising out of or relating to the Service.</p>
<p>Our total liability to you for all claims in any 12-month period is limited
to the amount you paid us for the Service in that period, or ZAR 1 000 if you
are on the free plan.</p>
<p>Nothing in these Terms excludes or limits liability that cannot lawfully be
excluded or limited, including liability for fraud, or your rights under the
Consumer Protection Act 68 of 2008 where it applies to you.</p>

<h2>13. Indemnity</h2>
<p>You agree to indemnify us against claims, losses and reasonable costs arising
from your breach of these Terms, your misuse of the Service, or content you
upload that infringes someone else's rights - except to the extent the claim is
caused by us.</p>

<h2>14. Changes to these Terms</h2>
<p>We may update these Terms from time to time. We will change the "Last
updated" date above and, for material changes, give notice in the app or by
email before they take effect. Continuing to use the Service after a change
takes effect means you accept the updated Terms.</p>

<h2>15. Governing law and disputes</h2>
<p>These Terms are governed by the laws of the Republic of South Africa. Before
starting formal proceedings, please contact us so we can try to resolve the
matter informally. If we cannot, the courts of South Africa have jurisdiction,
without affecting any right you have to bring a claim in the courts of the
country where you live.</p>

<h2>16. General</h2>
<ul>
<li>These Terms, together with the Privacy Policy, are the entire agreement
between us about the Service.</li>
<li>If any provision is found unenforceable, the rest stays in force.</li>
<li>Our failure to enforce a provision is not a waiver of it.</li>
<li>You may not transfer your rights under these Terms without our consent; we
may transfer ours as part of a business transfer.</li>
</ul>

<h2>17. Contact us</h2>
<ul>
<li>Email: <a href="mailto:ruzivoflow@gmail.com">ruzivoflow@gmail.com</a></li>
<li>Phone: <a href="tel:+27658261000">065 826 1000</a></li>
<li>Address: Beach Club, Hermanus, Western Cape, South Africa</li>
</ul>
""".strip().format(updated=LAST_UPDATED)


def _legal_stream():
    return [{
        "type": "legal",
        "id": str(uuid.uuid4()),
        "value": {
            "privacy_policy": PRIVACY_POLICY,
            "terms_of_service": TERMS_OF_SERVICE,
        },
    }]


def forwards_seed_legal(apps, schema_editor):
    HomePage = apps.get_model("home", "HomePage")

    for page in HomePage.objects.all():
        stream = _legal_stream()
        page.legal = stream
        page.save(update_fields=["legal"])

        # The Wagtail editor loads the latest revision, so leaving it alone
        # would restore the old stub on the next save. Earlier revisions still
        # hold the previous text if it is ever needed.
        revision = page.latest_revision
        if revision is None:
            continue

        stored = revision.content.get("hero")
        revision.content["legal"] = (
            json.dumps(stream) if isinstance(stored, str) else stream
        )
        revision.save(update_fields=["content"])


def backwards_noop(apps, schema_editor):
    pass


class Migration(migrations.Migration):

    dependencies = [
        ('home', '0022_hero_desktop_button'),
    ]

    operations = [
        migrations.RunPython(forwards_seed_legal, backwards_noop),
    ]
